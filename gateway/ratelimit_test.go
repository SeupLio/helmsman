package main

import (
	"testing"
	"time"
)

func TestTokenBucketBurstThenDeny(t *testing.T) {
	b := NewTokenBucket(2, 3)
	now := time.Now()
	allowed := 0
	for i := 0; i < 5; i++ {
		if b.Allow(now) {
			allowed++
		}
	}
	if allowed != 3 {
		t.Fatalf("burst 应为 3，实际 %d", allowed)
	}
}

func TestTokenBucketRefill(t *testing.T) {
	b := NewTokenBucket(10, 2)
	now := time.Now()
	if !b.Allow(now) || !b.Allow(now) {
		t.Fatal("前两个请求应通过")
	}
	if b.Allow(now) {
		t.Fatal("第三个请求应被拒绝")
	}
	later := now.Add(150 * time.Millisecond)
	if !b.Allow(later) {
		t.Fatal("150ms 后应补充 1.5 个令牌")
	}
}

func TestKeyedLimiterIsolation(t *testing.T) {
	l := NewKeyedLimiter(1, 1)
	now := time.Now()
	l.now = func() time.Time { return now }
	if !l.Allow("a") {
		t.Fatal("a 的第一个请求应通过")
	}
	if l.Allow("a") {
		t.Fatal("a 的第二个请求应被拒绝")
	}
	if !l.Allow("b") {
		t.Fatal("b 不应受 a 的桶影响")
	}
}

func TestLimiterAccuracyWithin5Percent(t *testing.T) {
	// 速率精度：20 rps、burst=1，模拟 10 秒（2000 × 5ms），有效放行速率应≈20/s（误差 <= 5%）
	l := NewKeyedLimiter(20, 1)
	start := time.Now()
	now := start
	count := 0
	for i := 0; i < 2000; i++ {
		now = now.Add(5 * time.Millisecond)
		l.now = func() time.Time { return now }
		if l.Allow("k") {
			count++
		}
	}
	elapsed := now.Sub(start).Seconds()
	effective := float64(count-1) / elapsed // 减去 burst 的 1 个令牌
	want := 20.0
	diff := effective - want
	if diff < 0 {
		diff = -diff
	}
	if diff/want > 0.05 {
		t.Fatalf("限流速率误差过大：期望 %.1f/s，实际 %.1f/s（放行 %d 次 / %.3fs）",
			want, effective, count, elapsed)
	}
}
