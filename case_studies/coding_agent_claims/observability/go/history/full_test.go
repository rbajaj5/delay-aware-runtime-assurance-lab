package main

import (
	"strings"
	"testing"
)

func TestFullCells(t *testing.T) {
	var r trial
	ids := map[string]string{}
	for i, key := range []string{"a", "b", "c"} {
		r.Tips[i] = key
		ids[key] = strings.Repeat(key, 40)
		r.Pairs[i].Tree = strings.Repeat(string(rune('d'+i)), 40)
	}
	joint := outcome{Tree: strings.Repeat("1", 40)}
	r.Joint = &[3]outcome{joint, joint, joint}
	for i, key := range cells(r, ids) {
		if key[0] != "abcdef1"[i] {
			t.Fatal(i, key)
		}
	}
	defer func() {
		if recover() == nil {
			t.Fatal("disagreeing orders must not share a test result")
		}
	}()
	r.Joint[2].Tree = ids["a"]
	cells(r, ids)
}

func TestPlainSuite(t *testing.T) {
	for _, c := range []struct {
		stdout string
		ok     bool
		want   string
	}{
		{"hello\r\nPASS\r\n", true, "pass"},
		{"--- FAIL: TestArgs (0.00s)\n    message\nFAIL\n", false, "failed"},
		{"PASS\n", false, "unavailable"},
		{"testing: warning: no tests to run\nPASS\n", true, "unavailable"},
		{"", true, "unavailable"},
	} {
		r := parsePlain([]byte(c.stdout), c.ok)
		if r.Status != c.want || (r.Status == "failed" && r.Problems[0] != "TestArgs") {
			t.Fatal(c, r)
		}
	}
}
