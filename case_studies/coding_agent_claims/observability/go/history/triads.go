package main

import (
	"fmt"
	"path/filepath"
	"slices"
	"strings"
)

// A study unit is three mutually incomparable commits. Candidate tips are
// parents of two-parent merges, in first-parent order. No merge outcome
// or test result is read during sampling.
type triple struct {
	Tips  [3]string
	Bases [3]string // AB, AC, BC
}
type cohort struct {
	Source   source
	Pool     int
	Eligible int
	Groups   []triple
}

var edges = [3][3]int{{0, 1, 2}, {0, 2, 1}, {1, 2, 0}}

func (h history) groups(s source) cohort {
	parents := map[string][]string{}
	for _, line := range strings.Split(h.git("rev-list", "--parents", s.Tip), "\n") {
		row := strings.Fields(line)
		parents[row[0]] = row[1:]
	}
	var pool []string
	for node := s.Tip; len(parents[node]) > 0; node = parents[node][0] {
		if len(parents[node]) == 2 {
			for _, p := range parents[node] {
				if !slices.Contains(pool, p) {
					pool = append(pool, p)
				}
			}
		}
	}
	// Compare root Go blob identities on both sides before keeping a pair.
	type edge struct{ a, b string }
	anc := map[string]map[string]bool{}
	var visit func(string) map[string]bool
	visit = func(id string) map[string]bool {
		if x := anc[id]; x != nil {
			return x
		}
		x := map[string]bool{id: true}
		for _, p := range parents[id] {
			for k := range visit(p) {
				x[k] = true
			}
		}
		anc[id] = x
		return x
	}
	visit(s.Tip)
	// Name-only diffs are batched in memory: for each root implementation
	// file, propagate blob identities through the graph from raw diff-tree.
	blobs := h.implementation(s.Tip, parents)
	valid := map[edge]string{}
	for i, a := range pool {
		for _, b := range pool[i+1:] {
			if anc[a][b] || anc[b][a] {
				continue
			}
			base := ""
			for k := range anc[a] {
				if !anc[b][k] {
					continue
				}
				if base == "" || anc[k][base] {
					base = k
				}
			}
			unique := base != ""
			for k := range anc[a] {
				if anc[b][k] && !anc[base][k] {
					unique = false
				}
			}
			if unique && blobs[a] != blobs[base] && blobs[b] != blobs[base] && blobs[a] != blobs[b] {
				valid[edge{a, b}] = base
			}
		}
	}
	c := cohort{Source: s, Pool: len(pool)}
	for i, a := range pool {
		for j := i + 1; j < len(pool); j++ {
			b := pool[j]
			ab := valid[edge{a, b}]
			if ab == "" {
				continue
			}
			for _, d := range pool[j+1:] {
				ac, bc := valid[edge{a, d}], valid[edge{b, d}]
				if ac == "" || bc == "" {
					continue
				}
				c.Eligible++
				c.Groups = append(c.Groups, triple{[3]string{a, b, d}, [3]string{ab, ac, bc}})
			}
		}
	}
	return c
}

func (h history) implementation(tip string, parents map[string][]string) map[string]string {
	raw := h.git("log", "--format=:%H", "--raw", "--no-abbrev", "--no-renames", "--diff-merges=first-parent", "--root", tip)
	type delta struct{ name, blob string }
	edits := map[string][]delta{}
	id := ""
	for _, line := range strings.Split(raw, "\n") {
		if line == "" {
			continue
		}
		if len(line) == 41 && line[0] == ':' {
			id = line[1:]
			continue
		}
		meta, name, ok := strings.Cut(line, "\t")
		if !ok || !production([]string{name}) {
			continue
		}
		fields := strings.Fields(meta)
		edits[id] = append(edits[id], delta{name, fields[3]})
	}
	trees := map[string]map[string]string{}
	ids := map[string]string{}
	var read func(string) map[string]string
	read = func(id string) map[string]string {
		if trees[id] != nil {
			return trees[id]
		}
		t := map[string]string{}
		if len(parents[id]) > 0 {
			for k, v := range read(parents[id][0]) {
				t[k] = v
			}
		}
		for _, d := range edits[id] {
			if d.blob == strings.Repeat("0", 40) {
				delete(t, d.name)
			} else {
				t[d.name] = d.blob
			}
		}
		var names []string
		for k, v := range t {
			names = append(names, k+":"+v)
		}
		slices.Sort(names)
		ids[id] = strings.Join(names, "\n")
		trees[id] = t
		return t
	}
	for id := range parents {
		read(id)
	}
	if len(trees[tip]) == 0 {
		panic("empty source tree")
	}
	return ids
}

var triadSources = append(slices.Clone(sources), source{"gorilla/mux", "db9d1d0073d27a0a2d9a8c1bc52aa0af4374d265"})
var moreSources = []source{
	{"go-chi/chi", "7a71d40988a63728d8a700c0667325ed29fd3933"},
	{"spf13/cobra", "7e347144575b042e329f09a3d14110197f6d293a"},
}
var contextPin = source{"gorilla/context", "6a490e2f9d5230449188a699ba53618c3364b26d"}

func runTriads(root, dir, out string, test, extend, legacy bool) {
	var groups []cohort
	study := triadSources
	if extend {
		study = moreSources
	}
	var compat *history
	if legacy {
		study = triadSources[2:]
		ctx := openHistory(root, dir, contextPin)
		compat = &ctx
	}
	for _, s := range study {
		h := openHistory(root, dir, s)
		c := h.groups(s)
		fmt.Println(s.Project, c.Pool, c.Eligible)
		if extend && len(c.Groups) > 300 {
			c.Groups = c.Groups[:300]
		}
		groups = append(groups, c)
		if c.Eligible > 0 {
			rows := h.batch(c, out)
			if test || legacy {
				h.testGroups(c, rows, out, compat)
			}
		}
	}
	filename := "triples.json"
	if extend {
		filename = "expanded.json"
	}
	writeJSON(filepath.Join(out, filename), groups)
}
