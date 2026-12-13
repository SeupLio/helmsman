package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func fakeUpstream(t *testing.T, model string) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if !strings.Contains(string(body), "model") {
			t.Errorf("上游没有收到合法请求体: %s", string(body))
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model": model,
			"choices": []any{map[string]any{"message": map[string]any{"content": "ok"}}},
			"usage": map[string]any{"prompt_tokens": 1000, "completion_tokens": 200,
				"prompt_tokens_details": map[string]any{"cached_tokens": 400}},
		})
	}))
}

func newTestGateway(t *testing.T, upstream string, rps float64, burst int) (*Gateway, string) {
	dir := t.TempDir()
	logPath := filepath.Join(dir, "req.jsonl")
	cfg := Config{Upstream: upstream, APIKeys: map[string]string{"k1": "user-a"},
		RPS: rps, Burst: burst, LogFile: logPath, MaxBodyBytes: 1 << 20}
	return NewGateway(cfg), logPath
}

func doRequest(g *Gateway, key, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewBufferString(body))
	if key != "" {
		req.Header.Set("X-API-Key", key)
	}
	rec := httptest.NewRecorder()
	g.ServeHTTP(rec, req)
	return rec
}

func TestAuthRejectsMissingKey(t *testing.T) {
	up := fakeUpstream(t, "local-7b")
	defer up.Close()
	g, _ := newTestGateway(t, up.URL, 100, 100)
	if rec := doRequest(g, "", `{"model":"local-7b"}`); rec.Code != 401 {
		t.Fatalf("无 key 应 401，实际 %d", rec.Code)
	}
	if rec := doRequest(g, "wrong", `{"model":"local-7b"}`); rec.Code != 401 {
		t.Fatalf("错误 key 应 401，实际 %d", rec.Code)
	}
}

func TestBillingRecordedAndReconciled(t *testing.T) {
	up := fakeUpstream(t, "local-7b")
	defer up.Close()
	g, logPath := newTestGateway(t, up.URL, 100, 100)
	rec := doRequest(g, "k1", `{"model":"local-7b","messages":[{"role":"user","content":"hi"}]}`)
	if rec.Code != 200 {
		t.Fatalf("请求应成功，实际 %d", rec.Code)
	}
	data, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatal(err)
	}
	var e Entry
	line := strings.TrimSpace(strings.Split(string(data), "\n")[0])
	if err := json.Unmarshal([]byte(line), &e); err != nil {
		t.Fatalf("日志不是合法 JSON: %v (%s)", err, line)
	}
	if e.PromptTok != 1000 || e.ComplTok != 200 || e.CachedTok != 400 {
		t.Fatalf("usage 不一致: %+v", e)
	}
	want := CostUSD("local-7b", 1000, 200, 400)
	if e.CostUSD != want {
		t.Fatalf("计费不一致: got %f want %f", e.CostUSD, want)
	}
	if e.KeyID != "user-a" {
		t.Fatalf("key 映射错误: %s", e.KeyID)
	}
}

func TestRateLimitReturns429(t *testing.T) {
	up := fakeUpstream(t, "local-7b")
	defer up.Close()
	g, _ := newTestGateway(t, up.URL, 0.001, 1)
	if rec := doRequest(g, "k1", `{"model":"local-7b"}`); rec.Code != 200 {
		t.Fatalf("第一个请求应通过，实际 %d", rec.Code)
	}
	if rec := doRequest(g, "k1", `{"model":"local-7b"}`); rec.Code != 429 {
		t.Fatalf("第二个请求应被限流，实际 %d", rec.Code)
	}
}

func TestMetricsEndpoint(t *testing.T) {
	up := fakeUpstream(t, "local-7b")
	defer up.Close()
	g, _ := newTestGateway(t, up.URL, 100, 100)
	doRequest(g, "k1", `{"model":"local-7b"}`)
	req := httptest.NewRequest("GET", "/metrics", nil)
	rec := httptest.NewRecorder()
	g.ServeHTTP(rec, req)
	body := rec.Body.String()
	if !strings.Contains(body, "gateway_requests_total") || !strings.Contains(body, "gateway_cost_usd_total") {
		t.Fatalf("metrics 缺少关键指标: %s", body)
	}
}
