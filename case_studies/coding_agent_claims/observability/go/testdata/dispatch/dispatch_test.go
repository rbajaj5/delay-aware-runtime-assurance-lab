package dispatch

import "testing"

func TestRetryBudget(t *testing.T) {
	if ms := Attempts() * TimeoutMS(); ms > 100 || ms < 1 {
		t.Fatalf("retry budget: %d ms, expected 1..100", ms)
	}
}

func TestQueue(t *testing.T) {
	if Workers() < 1 || Workers() > Capacity() || !CanStart(0) || CanStart(100) {
		t.Fatal("invalid queue limits")
	}
}

func TestOrdinaryRoute(t *testing.T) {
	if Route("sales") != "sales" {
		t.Fatal("lost ordinary route")
	}
}
