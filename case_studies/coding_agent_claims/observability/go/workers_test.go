package main

import (
	"bytes"
	"reflect"
	"slices"
	"testing"
)

func TestConcurrentStudy(t *testing.T) {
	result, err := study(64)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Matched) != 39 || len(result.Orders) != 10 {
		t.Fatal("missing cells")
	}
	counts := map[string]int{}
	for _, cell := range result.Orders {
		counts[cell.Test+"/"+cell.Policy] += cell.Count
		r := cell.Example
		preservesBoth := cell.First == "serial" || cell.Test == "handoff" && cell.First == "A"
		if r.Blocked {
			t.Fatal("unexpected block", cell)
		}
		if preservesBoth {
			if len(r.Review)+len(r.Lost) != 0 || !slices.Equal(r.Final, []string{"A", "B"}) {
				t.Fatal(cell)
			}
			continue
		}
		if r.Wait != 4 {
			t.Fatal("unexpected wait", cell)
		}
		switch cell.Policy {
		case "timeout":
			lost, saved := "A", "B"
			if cell.Test == "publish" && cell.First == "B" {
				lost, saved = saved, lost
			}
			if !slices.Equal(r.Lost, []string{lost}) || len(r.Review) != 0 || !slices.Equal(r.Final, []string{saved}) {
				t.Fatal(cell)
			}
		case "fenced":
			if len(r.Lost) != 0 || !slices.Equal(r.Review, []string{"A"}) || !slices.Equal(r.Final, []string{"B"}) {
				t.Fatal(cell)
			}
		default:
			t.Fatal("unexpected contender", cell)
		}
	}
	if len(counts) != 6 {
		t.Fatal(counts)
	}
	for name, n := range counts {
		if n != 64 {
			t.Fatal(name, n)
		}
	}
}

func TestConcurrentExport(t *testing.T) {
	result, err := study(2)
	if err != nil {
		t.Fatal(err)
	}
	original := simulateAll()
	original.Runs = result.Matched
	if !reflect.DeepEqual(original, simulateAll()) {
		t.Fatal("matched results changed")
	}
	var rows []record
	for i, r := range result.Matched {
		rows = append(rows, events(i/3+1, r.Policy, r.Trace)...)
	}
	stream, doc, err := pair(rows)
	if err != nil {
		t.Fatal(err)
	}
	for suffix, records := range map[string][]record{"atif-e": stream, "atif": doc} {
		data, err := jsonLines(records)
		if err != nil {
			t.Fatal(err)
		}
		want := fixture(t, "traces/all."+suffix+".jsonl")
		lines := bytes.Split(bytes.TrimSpace(data), []byte("\n"))
		saved := bytes.Split(bytes.TrimSpace(want), []byte("\n"))
		if len(lines) != len(saved) {
			t.Fatal("record count mismatch")
		}
		for i, line := range lines {
			equalJSON(t, i+1, line, saved[i])
		}
	}
}
