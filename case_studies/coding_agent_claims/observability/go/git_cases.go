package main

import (
	"embed"
	"fmt"
	"go/format"
	"strings"
)

// These trusted, self-contained fixtures are the only code the experiment runs.
//
//go:embed testdata/dispatch/*.go
var sourceFiles embed.FS

type change struct {
	File   string `json:"file"`
	Before string `json:"before"`
	After  string `json:"after"`
	Intent string `json:"intent"`
}

type sourcePair struct {
	Name string `json:"name"`
	A    change `json:"a"`
	B    change `json:"b"`
}

func sourcePairs() []sourcePair {
	attempts := change{"policy.go", "return 2", "return 3", "Attempts() == 3"}
	vip := change{"route.go", "return customer", "if customer == \"vip\" { return \"priority\" }; return customer", `Route("vip") == "priority"`}
	capacity := change{"policy.go", "return 16", "return 20", "Capacity() == 20"}
	return []sourcePair{
		{"separate_files", attempts, vip},
		{"separate_functions", change{"policy.go", "return 4", "return 6", "Workers() == 6"}, change{"policy.go", "return 30", "return 40", "TimeoutMS() == 40"}},
		{"same_change", capacity, capacity},
		{"new_helpers", change{"backoff.go", "", "func Backoff(n int) int { return n*n }", "Backoff(3) == 9"}, change{"jitter.go", "", "func Jitter(n int) int { return n%7 }", "Jitter(17) == 3"}},
		{"compatible_routes", change{"route.go", "return Label(customer)", "if customer == \"\" {return \"default\"}; return Label(customer)", `Route("") == "default"`}, vip},
		{"same_line", attempts, change{"policy.go", "return 2", "return 1", "Attempts() == 1"}},
		{"duplicate_symbol", change{"left.go", "", "func Limit() int {return 10}", "Limit() == 10"}, change{"right.go", "", "func Limit() int {return 11}", "Limit() == 11"}},
		{"retry_budget", attempts, change{"policy.go", "return 30", "return 40", "TimeoutMS() == 40"}},
		{"bypassed_route", change{"route.go", "return Label(customer)", "if customer == \"\" {return \"default\"}; return customer", `Route("") == "default"`}, vip},
		{"fast_path", change{"policy.go", "return depth < Capacity()", "if depth < 0 {return false}; if depth < 12 {return true}; return depth < Capacity()", "!CanStart(-1)"}, change{"policy.go", "return 16", "return 8", "Capacity() == 8"}},
	}
}

func (c change) apply(base []byte) ([]byte, error) {
	src := "package dispatch\n\n" + c.After + "\n"
	if c.Before != "" {
		if strings.Count(string(base), c.Before) != 1 {
			return nil, fmt.Errorf("ambiguous patch to %s", c.File)
		}
		src = strings.Replace(string(base), c.Before, c.After, 1)
	}
	return format.Source([]byte(src))
}

func (c change) intentTest(who string) []byte {
	return []byte(fmt.Sprintf("package dispatch\nimport \"testing\"\nfunc TestIntent%s(t *testing.T) { if !(%s) { t.Error(%q) } }\n", who, c.Intent, "expected "+c.Intent))
}
