package main

import (
	"sync"
	"time"
)

// TokenBucket 是单个 key 的令牌桶。
type TokenBucket struct {
	capacity   float64
	tokens     float64
	rate       float64 // tokens per second
	lastRefill time.Time
}

func NewTokenBucket(rate float64, burst int) *TokenBucket {
	return &TokenBucket{capacity: float64(burst), tokens: float64(burst), rate: rate, lastRefill: time.Now()}
}

func (b *TokenBucket) refill(now time.Time) {
	elapsed := now.Sub(b.lastRefill).Seconds()
	if elapsed > 0 {
		b.tokens = minFloat(b.capacity, b.tokens+elapsed*b.rate)
		b.lastRefill = now
	}
}

func (b *TokenBucket) Allow(now time.Time) bool {
	b.refill(now)
	if b.tokens >= 1-1e-9 {
		b.tokens -= 1
		return true
	}
	return false
}

// KeyedLimiter 按 key 维护独立令牌桶（并发安全）。
type KeyedLimiter struct {
	mu      sync.Mutex
	buckets map[string]*TokenBucket
	rate    float64
	burst   int
	now     func() time.Time
}

func NewKeyedLimiter(rate float64, burst int) *KeyedLimiter {
	return &KeyedLimiter{buckets: map[string]*TokenBucket{}, rate: rate, burst: burst, now: time.Now}
}

func (l *KeyedLimiter) Allow(key string) bool {
	l.mu.Lock()
	b, ok := l.buckets[key]
	if !ok {
		b = NewTokenBucket(l.rate, l.burst)
		l.buckets[key] = b
	}
	l.mu.Unlock()
	return b.Allow(l.now())
}

func minFloat(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}
