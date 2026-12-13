package main

import (
	"math"
	"testing"
)

func almost(a, b float64) bool {
	return math.Abs(a-b) < 1e-9
}

func TestCostWithCachedDiscount(t *testing.T) {
	// local-7b: input 0.06 / output 0.12 / cached 0.012（每百万 token）
	c := CostUSD("local-7b", 1_000_000, 1_000_000, 400_000)
	want := 600_000*0.06/1e6 + 400_000*0.012/1e6 + 1_000_000*0.12/1e6
	if !almost(c, want) {
		t.Fatalf("cost=%f want=%f", c, want)
	}
}

func TestCostUnknownModelIsZero(t *testing.T) {
	if CostUSD("not-in-table", 1000, 1000, 0) != 0 {
		t.Fatal("未知模型应按 0 计费（并可在日志中发现）")
	}
}

func TestCostPrefixMatch(t *testing.T) {
	c := CostUSD("local-7b-instruct-v2", 1000, 100, 0)
	if c <= 0 {
		t.Fatal("前缀匹配应命中 local-7b 价目表")
	}
}

func TestCachedCannotExceedPrompt(t *testing.T) {
	a := CostUSD("local-3b", 1000, 0, 5000)
	b := CostUSD("local-3b", 1000, 0, 1000)
	if !almost(a, b) {
		t.Fatal("cached 超过 prompt 时应截断")
	}
}
