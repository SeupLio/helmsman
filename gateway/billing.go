package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
)

// Price 是每 100 万 token 的价格（美元）。cached 为负数表示不打折。
type Price struct {
	Input     float64 `json:"input"`
	Output    float64 `json:"output"`
	CachedIn  float64 `json:"cached_input"`
}

var defaultPrices = map[string]Price{
	"local-7b":      {Input: 0.06, Output: 0.12, CachedIn: 0.012},
	"local-3b":      {Input: 0.03, Output: 0.06, CachedIn: 0.006},
	"mid-api":       {Input: 0.50, Output: 1.50, CachedIn: 0.125},
	"frontier-api":  {Input: 3.00, Output: 15.00, CachedIn: 0.30},
}

var pricesMu sync.RWMutex

func loadPrices() map[string]Price {
	pricesMu.RLock()
	defer pricesMu.RUnlock()
	if p := os.Getenv("HELM_GATEWAY_PRICES"); p != "" {
		if data, err := os.ReadFile(p); err == nil {
			var m map[string]Price
			if json.Unmarshal(data, &m) == nil && len(m) > 0 {
				return m
			}
		}
	}
	return defaultPrices
}

func priceFor(model string) Price {
	table := loadPrices()
	if p, ok := table[model]; ok {
		return p
	}
	keys := make([]string, 0, len(table))
	for k := range table {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if strings.HasPrefix(model, k) {
			return table[k]
		}
	}
	return Price{}
}

// CostUSD 按价目表计费：缓存命中部分按 cached_input 单价，其余按 input 单价。
func CostUSD(model string, prompt, completion, cached int) float64 {
	p := priceFor(model)
	if p.Input == 0 && p.Output == 0 {
		return 0
	}
	cachedIn := p.CachedIn
	if cachedIn < 0 {
		cachedIn = p.Input
	}
	if cached < 0 {
		cached = 0
	}
	if cached > prompt {
		cached = prompt
	}
	uncached := prompt - cached
	cost := float64(uncached)*p.Input + float64(cached)*cachedIn + float64(completion)*p.Output
	return cost / 1e6
}

// FileLogger 把请求日志追加到 JSONL（Postgres 不可用时的降级路径）。
type FileLogger struct {
	path string
	mu   sync.Mutex
}

func NewFileLogger(path string) *FileLogger {
	if dir := filepath.Dir(path); dir != "" {
		_ = os.MkdirAll(dir, 0o755)
	}
	return &FileLogger{path: path}
}

func (l *FileLogger) Log(e Entry) {
	data, err := json.Marshal(e)
	if err != nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	f, err := os.OpenFile(l.path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	_, _ = f.Write(append(data, '\n'))
}

func (l *FileLogger) Close() {}
