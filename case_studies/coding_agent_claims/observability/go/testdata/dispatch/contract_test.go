package dispatch

import "testing"

// A documented admission rule, evaluated before publication by the last arm.
func TestFullQueue(t *testing.T) {
	if CanStart(Capacity()) {
		t.Fatal("full queue accepted another request")
	}
}
