package dispatch

import "testing"

// Installed only after the simulated policy refs have been decided.
func TestDepthBoundary(t *testing.T) {
	for depth := 0; depth <= 100; depth++ {
		if CanStart(depth) != (depth < Capacity()) {
			t.Fatalf("depth %d disagrees with capacity %d", depth, Capacity())
		}
	}
}

func TestNonemptyRoutes(t *testing.T) {
	for _, customer := range []string{"vip", "sales", "east", "west"} {
		if Route(customer) != Label(customer) {
			t.Fatalf("route disagrees with label for %q", customer)
		}
	}
}
