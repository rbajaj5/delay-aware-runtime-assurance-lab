package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"time"
)

type checked struct {
	Status   string
	Passed   int
	Skipped  []string `json:",omitempty"`
	Problems []string `json:",omitempty"`
}
type sweep struct {
	SpringPin         string   `json:",omitempty"`
	SpringTrees       []string `json:",omitempty"`
	NoFlags           bool     `json:",omitempty"`
	Source            source
	Dependencies      []source
	Go, Git, OS, Arch string
	Workers           int
	Tips              map[string]string
	Checks            map[string]checked
}

func readFrozen(name string, into any) {
	b, err := os.ReadFile(filepath.Join("../triple-results", name+".json"))
	must(err)
	must(json.Unmarshal(b, into))
}

// Only test a joint snapshot once if all three orders have identical content.
func cells(r trial, tips map[string]string) [7]string {
	if r.Joint == nil || r.Joint[0].Tree != r.Joint[1].Tree || r.Joint[0].Tree != r.Joint[2].Tree {
		panic("missing or order-dependent tree")
	}
	var ids [7]string
	for i, t := range r.Tips {
		ids[i] = tips[t]
		ids[3+i] = r.Pairs[i].Tree
	}
	ids[6] = r.Joint[0].Tree
	for _, k := range ids {
		if len(k) != 40 {
			panic("missing tree")
		}
	}
	return ids
}

func pins(name string) []source {
	switch name {
	case "mux":
		return []source{contextPin}
	case "cobra":
		return []source{
			{"spf13/pflag", "08b1a584251b5b62f458943640fc8ebd4d50aaa5"},
			{"inconshreveable/mousetrap", "76626ae9c91c4f2a10f34cad8ce83ea42c93bb75"},
			{"cpuguy83/go-md2man", "71acacd42f85e5e82f70a55327789582a5200a90"},
			{"russross/blackfriday", "45f5800b758cf5de7d0639ecdf072f2279c635e0"},
			{"shurcooL/sanitized_anchor_name", "10ef21a441db47d8b13ebcc5fd2310f636973c77"},
		}
	case "pflag", "uuid":
		return nil
	default:
		panic("unsupported project")
	}
}

func modules(root, mirrors string, deps []source) string {
	var extra strings.Builder
	for _, dep := range deps {
		h := openHistory(root, mirrors, dep)
		name := "lib-" + filepath.Base(dep.Project)
		sub := filepath.Join(root, name)
		must(os.Mkdir(sub, 0700))
		lib := "github.com/" + dep.Project
		must(os.WriteFile(filepath.Join(sub, "go.mod"), []byte("module "+lib+"\n\ngo 1.22\n"), 0600))
		fmt.Fprintf(&extra, "\nrequire %s v0.0.0\nreplace %s => ../%s\n", lib, lib, name)
		ref := dep.Tip
		if dep.Project == "cpuguy83/go-md2man" {
			sub = filepath.Join(sub, "md2man")
			must(os.Mkdir(sub, 0700))
			ref += ":md2man"
		}
		h.extract(ref, sub, nil, func(n string) bool { return !strings.HasSuffix(n, "_test.go") })
	}
	return extra.String()
}

func runFull(root, mirrors, out, name string, workers int, plain, era bool) {
	deps := pins(name)
	var src source
	for _, s := range slices.Concat(triadSources, moreSources) {
		if filepath.Base(s.Project) == name {
			src = s
		}
	}
	if src.Project == "" {
		panic("unknown pin")
	}
	h := openHistory(root, mirrors, src)
	c := h.groups(src)
	var manifest []cohort
	file := "triples"
	if name == "cobra" {
		file = "expanded"
	}
	readFrozen(file, &manifest)
	if len(c.Groups) == 0 || !slices.ContainsFunc(manifest, func(f cohort) bool { return reflect.DeepEqual(f, c) }) {
		panic("cohort drift")
	}
	rows := h.batch(c, out)
	var frozen []trial
	readFrozen(name, &frozen)
	if !reflect.DeepEqual(rows, frozen) {
		panic("Git replay drift")
	}
	view := history{filepath.Join(h.dir, "lane0"), h.mirror + string(os.PathListSeparator) + filepath.Join(h.dir, "objects")}
	log := sweep{NoFlags: plain, Source: src, Dependencies: deps, Go: runtime.Version(), Git: h.git("--version"), OS: runtime.GOOS, Arch: runtime.GOARCH, Workers: workers, Tips: map[string]string{}, Checks: map[string]checked{}}
	trees := map[string]string{}
	spring := map[string]bool{}
	for _, line := range strings.Split(h.git("log", "--format=%H %T %cs", src.Tip), "\n") {
		v := strings.Fields(line)
		trees[v[0]] = v[1]
		spring[v[0]] = v[2] < "2015-05-01"
	}
	extra := modules(root, mirrors, deps)
	older := extra
	if era {
		log.SpringPin = "db78b3f83a8d9270e6bdab11e0b94c26963ab3d2"
		dep := history{filepath.Join(root, "pflag"), filepath.Join(mirrors, "pflag.git", "objects")}
		path := filepath.Join(root, "lib-april")
		must(os.Mkdir(path, 0700))
		dep.extract(log.SpringPin, path, nil, func(n string) bool { return !strings.HasSuffix(n, "_test.go") })
		must(os.WriteFile(filepath.Join(path, "go.mod"), []byte("module github.com/spf13/pflag\n\ngo 1.22\n"), 0600))
		older = strings.Replace(extra, "../lib-pflag", "../lib-april", 1)
	}
	env := map[string]string{}
	var queue []string
	for _, r := range rows {
		mod := extra
		if era && spring[r.Tips[0]] {
			mod = older
		}
		for _, id := range r.Tips {
			if era && spring[id] != spring[r.Tips[0]] {
				panic("mixed eras")
			}
			log.Tips[id] = trees[id]
		}
		for _, id := range cells(r, log.Tips) {
			if previous, seen := env[id]; !seen {
				env[id] = mod
				if mod != extra {
					log.SpringTrees = append(log.SpringTrees, id)
				}
				queue = append(queue, id)
			} else if previous != mod {
				panic("tree shared across environments")
			}
		}
	}
	fmt.Println(name, len(rows), "groups,", len(queue), "unique trees")
	jobs := make(chan string, len(queue))
	for _, id := range queue {
		jobs <- id
	}
	close(jobs)
	type result struct {
		id    string
		check checked
	}
	done := make(chan result)
	for range workers {
		go func() {
			for id := range jobs {
				dir, err := os.MkdirTemp(root, "suite-")
				must(err)
				view.extract(id, dir, nil, func(string) bool { return true })
				r := exercise(dir, src.Project, env[id], true, plain)
				must(os.RemoveAll(dir))
				passed := len(r.Tests)
				if plain {
					passed = -1
				} // No verbose test events without flags.
				done <- result{id, checked{r.Status, passed, r.Skipped, r.Problems}}
			}
		}()
	}
	counts := map[string]int{}
	for range queue {
		r := <-done
		log.Checks[r.id] = r.check
		counts[r.check.Status]++
		n := len(log.Checks)
		if n == 1 || n%20 == 0 || n == len(queue) {
			fmt.Println(name, n, counts, r.check.Problems)
			writeJSON(filepath.Join(out, "checks.json"), log)
		}
	}
}

// The old CLI reads the go test harness flags. Do not change any source:
// run the exact compiled test suite with an empty argument list instead.
func noFlags(parent context.Context, dir string, env []string) testResult {
	ctx, cancel := context.WithTimeout(parent, 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, filepath.Join(dir, "suite.exe"))
	cmd.Dir, cmd.Env = dir, env
	out, err := cmd.CombinedOutput()
	if ctx.Err() != nil {
		return testResult{Status: "unavailable", Problems: []string{"test process deadline exceeded"}}
	}
	return parsePlain(out, err == nil)
}

func parsePlain(out []byte, ok bool) testResult {
	var failures []string
	for _, line := range strings.Split(string(out), "\n") {
		if rest, found := strings.CutPrefix(line, "--- FAIL: "); found {
			if v := strings.Fields(rest); len(v) > 0 {
				failures = append(failures, v[0])
			}
		}
	}
	if !ok && len(failures) > 0 {
		return testResult{Status: "failed", Problems: failures}
	}
	if ok && len(failures) == 0 && !bytes.Contains(out, []byte("no tests to run")) && bytes.HasSuffix(bytes.TrimSpace(out), []byte("PASS")) {
		return testResult{Status: "pass"}
	}
	return testResult{Status: "unavailable", Problems: []string{"no conclusive suite result"}}
}
