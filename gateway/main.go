// Package main 是 Helmsman 的 OpenAI 兼容 Go 网关。
//
// 能力：API key 鉴权、按 key 令牌桶限流、按模型价目表计费、请求日志（Postgres 或 JSONL）、
// Prometheus 文本指标。设计目标是 300 行以内可审计，便于面试时逐行讲清楚。
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type Config struct {
	Listen        string
	Upstream      string
	APIKeys       map[string]string // key -> key_id
	RPS           float64
	Burst         int
	DSN           string
	LogFile       string
	MaxBodyBytes  int64
}

type Logger interface {
	Log(Entry)
	Close()
}

type Entry struct {
	RequestID  string  `json:"request_id"`
	KeyID      string  `json:"key_id"`
	Model      string  `json:"model"`
	PromptTok  int     `json:"prompt_tokens"`
	ComplTok   int     `json:"completion_tokens"`
	CachedTok  int     `json:"cached_tokens"`
	CostUSD    float64 `json:"cost_usd"`
	LatencyMS  float64 `json:"latency_ms"`
	Status     int     `json:"status"`
	Upstream   string  `json:"upstream"`
	Error      string  `json:"error,omitempty"`
	CreatedAt  string  `json:"created_at"`
}

type Gateway struct {
	cfg     Config
	limiter *KeyedLimiter
	logger  Logger
	proxy   *httputil.ReverseProxy
	metrics *Metrics
}

type Metrics struct {
	Requests   atomic.Int64
	Rejected   atomic.Int64
	TokensIn   atomic.Int64
	TokensOut  atomic.Int64
	CostMicros atomic.Int64
	mu         sync.Mutex
	byStatus   map[int]int64
	byModel    map[string]int64
}

func NewMetrics() *Metrics {
	return &Metrics{byStatus: map[int]int64{}, byModel: map[string]int64{}}
}

func (m *Metrics) Observe(status int, model string, in, out int) {
	m.Requests.Add(1)
	m.TokensIn.Add(int64(in))
	m.TokensOut.Add(int64(out))
	m.mu.Lock()
	m.byStatus[status]++
	m.byModel[model]++
	m.mu.Unlock()
}

func main() {
	cfg := Config{
		Listen:       env("HELM_GATEWAY_LISTEN", "127.0.0.1:11434"),
		Upstream:     env("HELM_GATEWAY_UPSTREAM", "http://127.0.0.1:8000/v1"),
		RPS:          envFloat("HELM_GATEWAY_RPS", 4),
		Burst:        envInt("HELM_GATEWAY_BURST", 8),
		DSN:          os.Getenv("HELM_GATEWAY_DSN"),
		LogFile:      env("HELM_GATEWAY_LOG", "runs/gateway_requests.jsonl"),
		MaxBodyBytes: 4 << 20,
		APIKeys:      parseKeys(env("HELM_GATEWAY_KEYS", "dev-key:dev")),
	}
	gw := NewGateway(cfg)
	log.Printf("gateway listening on %s -> %s (rps=%.1f burst=%d keys=%d)",
		cfg.Listen, cfg.Upstream, cfg.RPS, cfg.Burst, len(cfg.APIKeys))
	if err := http.ListenAndServe(cfg.Listen, gw); err != nil {
		log.Fatal(err)
	}
}

func NewGateway(cfg Config) *Gateway {
	target, err := url.Parse(cfg.Upstream)
	if err != nil {
		log.Fatalf("bad upstream: %v", err)
	}
	var lg Logger
	if cfg.DSN != "" {
		if pgl, err := NewPostgresLogger(cfg.DSN); err == nil {
			lg = pgl
		} else {
			log.Printf("postgres logger unavailable (%v), fallback to file", err)
			lg = NewFileLogger(cfg.LogFile)
		}
	} else {
		lg = NewFileLogger(cfg.LogFile)
	}
	return &Gateway{
		cfg:     cfg,
		limiter: NewKeyedLimiter(cfg.RPS, cfg.Burst),
		logger:  lg,
		proxy:   httputil.NewSingleHostReverseProxy(target),
		metrics: NewMetrics(),
	}
}

func (g *Gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/healthz":
		writeJSON(w, 200, map[string]any{"ok": true, "keys": len(g.cfg.APIKeys)})
		return
	case "/metrics":
		g.writeMetrics(w, r)
		return
	}
	if !strings.HasPrefix(r.URL.Path, "/v1/") {
		http.NotFound(w, r)
		return
	}
	key := extractKey(r)
	keyID, ok := g.cfg.APIKeys[key]
	if key == "" || !ok {
		g.metrics.Rejected.Add(1)
		writeJSON(w, 401, map[string]any{"error": "invalid api key"})
		return
	}
	if !g.limiter.Allow(keyID) {
		g.metrics.Rejected.Add(1)
		w.Header().Set("Retry-After", "1")
		writeJSON(w, 429, map[string]any{"error": "rate limit exceeded"})
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, g.cfg.MaxBodyBytes))
	if err != nil {
		writeJSON(w, 400, map[string]any{"error": "read body failed"})
		return
	}
	var req struct {
		Model  string `json:"model"`
		Stream bool   `json:"stream"`
	}
	_ = json.Unmarshal(body, &req)
	start := time.Now()
	requestID := fmt.Sprintf("gw-%d", time.Now().UnixNano())
	rec := &respRecorder{header: http.Header{}, status: 200}
	r2 := r.Clone(r.Context())
	r2.Body = io.NopCloser(bytes.NewReader(body))
	r2.ContentLength = int64(len(body))
	r2.Header.Set("X-Helm-Key", keyID)
	r2.Header.Set("X-Helm-Request-Id", requestID)
	g.proxy.ServeHTTP(rec, r2)
	latency := float64(time.Since(start).Microseconds()) / 1000.0
	for k, vs := range rec.header {
		for _, v := range vs {
			w.Header().Add(k, v)
		}
	}
	w.WriteHeader(rec.status)
	_, _ = w.Write(rec.body.Bytes())

	entry := Entry{RequestID: requestID, KeyID: keyID, Model: req.Model, LatencyMS: latency,
		Status: rec.status, Upstream: g.cfg.Upstream, CreatedAt: time.Now().UTC().Format(time.RFC3339Nano)}
	if rec.status == 200 && !req.Stream {
		var resp struct {
			Model string `json:"model"`
			Usage struct {
				PromptTokens       int `json:"prompt_tokens"`
				CompletionTokens   int `json:"completion_tokens"`
				PromptTokensDetail struct {
					CachedTokens int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
		}
		if json.Unmarshal(rec.body.Bytes(), &resp) == nil {
			entry.PromptTok = resp.Usage.PromptTokens
			entry.ComplTok = resp.Usage.CompletionTokens
			entry.CachedTok = resp.Usage.PromptTokensDetail.CachedTokens
			if resp.Model != "" {
				entry.Model = resp.Model
			}
			entry.CostUSD = CostUSD(entry.Model, entry.PromptTok, entry.ComplTok, entry.CachedTok)
			g.metrics.CostMicros.Add(int64(entry.CostUSD * 1e6))
			g.metrics.Observe(entry.Status, entry.Model, entry.PromptTok, entry.ComplTok)
		}
	} else {
		g.metrics.Observe(entry.Status, entry.Model, 0, 0)
	}
	if rec.status != 200 {
		entry.Error = rec.body.String()[: min(200, rec.body.Len())]
	}
	g.logger.Log(entry)
}

func (g *Gateway) writeMetrics(w http.ResponseWriter, _ *http.Request) {
	m := g.metrics
	m.mu.Lock()
	defer m.mu.Unlock()
	var b strings.Builder
	b.WriteString("# HELP gateway_requests_total 请求总数\n# TYPE gateway_requests_total counter\n")
	for st, n := range m.byStatus {
		fmt.Fprintf(&b, "gateway_requests_total{status=\"%d\"} %d\n", st, n)
	}
	b.WriteString("# TYPE gateway_ratelimited_total counter\n")
	fmt.Fprintf(&b, "gateway_ratelimited_total %d\n", m.Rejected.Load())
	b.WriteString("# TYPE gateway_tokens_total counter\n")
	fmt.Fprintf(&b, "gateway_tokens_total{direction=\"input\"} %d\n", m.TokensIn.Load())
	fmt.Fprintf(&b, "gateway_tokens_total{direction=\"output\"} %d\n", m.TokensOut.Load())
	b.WriteString("# TYPE gateway_cost_usd_total counter\n")
	fmt.Fprintf(&b, "gateway_cost_usd_total %.6f\n", float64(m.CostMicros.Load())/1e6)
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	_, _ = w.Write([]byte(b.String()))
}

type respRecorder struct {
	header http.Header
	body   bytes.Buffer
	status int
}

func (r *respRecorder) Header() http.Header { return r.header }
func (r *respRecorder) Write(b []byte) (int, error) {
	return r.body.Write(b)
}
func (r *respRecorder) WriteHeader(status int) { r.status = status }

func extractKey(r *http.Request) string {
	if k := r.Header.Get("X-API-Key"); k != "" {
		return k
	}
	auth := r.Header.Get("Authorization")
	if strings.HasPrefix(auth, "Bearer ") {
		return strings.TrimPrefix(auth, "Bearer ")
	}
	return r.URL.Query().Get("api_key")
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func env(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

func envInt(k string, def int) int {
	if v := os.Getenv(k); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}

func envFloat(k string, def float64) float64 {
	if v := os.Getenv(k); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			return f
		}
	}
	return def
}

func parseKeys(s string) map[string]string {
	out := map[string]string{}
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if i := strings.Index(part, ":"); i > 0 {
			out[part[:i]] = part[i+1:]
		} else {
			out[part] = part
		}
	}
	return out
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

var _ = context.Background
