package main

import "testing"

func TestNamedComparisons(t *testing.T) {
	var rows [7]map[string]bool
	for i := range rows {
		rows[i] = map[string]bool{"x": true, "y": true}
	}
	rows[3]["x"] = false
	rows[6]["y"] = false
	if c := tally(rows, 2); c != (counts{complete: 1, eligible: 1, candidates: 1}) {
		t.Fatal(c)
	}
	delete(rows[0], "x")
	if c := tally(rows, 2); c != (counts{}) {
		t.Fatal(c)
	}
	rows[0]["changed"] = true
	if c := tally(rows, 2); c != (counts{}) {
		t.Fatal(c)
	}
}
