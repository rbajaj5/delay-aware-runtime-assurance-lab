package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

type outcome struct {
	Tree     string   `json:",omitempty"`
	Conflict []string `json:",omitempty"`
}
type trial struct {
	Tips  [3]string
	Pairs [3]outcome
	Joint *[3]outcome `json:",omitempty"`
}

// A single merge-tree process per lane avoids launching Git per edge.
// --stdin returns status, tree and paths delimited by NUL, then a blank.
func (h history) batchMerge(requests []string) map[string]outcome {
	result := map[string]outcome{}
	if len(requests) == 0 {
		return result
	}
	raw, err := h.input(strings.Join(requests, "\n")+"\n", "merge-tree", "--write-tree", "--name-only", "--no-messages", "--stdin")
	must(err)
	messages := strings.Split(string(raw), "\x00\x00")
	if len(messages) != len(requests)+1 || messages[len(requests)] != "" {
		panic(fmt.Sprintf("bad response %d for %d", len(messages), len(requests)))
	}
	for i, key := range requests {
		fields := strings.Split(messages[i], "\x00")
		if len(fields) < 2 || len(fields[1]) != 40 {
			panic("no tree")
		}
		switch fields[0] {
		case "1":
			result[key] = outcome{Tree: fields[1]}
		case "0":
			if len(fields) < 3 {
				panic("no conflict path")
			}
			result[key] = outcome{Conflict: fields[2:]}
		default:
			panic("invalid merge status")
		}
	}
	return result
}

func (h history) batch(c cohort, out string) []trial {
	rows := make([]trial, len(c.Groups))
	var requests []string
	seen := map[string]bool{}
	for i, t := range c.Groups {
		rows[i].Tips = t.Tips
		for _, e := range edges {
			k := t.Tips[e[0]] + " " + t.Tips[e[1]]
			if !seen[k] {
				seen[k] = true
				requests = append(requests, k)
			}
		}
	}
	pairs := h.batchMerge(requests)
	commits := map[string]string{}
	clean := 0
	for i, t := range c.Groups {
		ok := true
		for j, e := range edges {
			v := pairs[t.Tips[e[0]]+" "+t.Tips[e[1]]]
			rows[i].Pairs[j] = v
			if v.Tree == "" {
				ok = false
			}
		}
		if !ok {
			continue
		}
		clean++
		rows[i].Joint = new([3]outcome)
		for j, e := range edges {
			a, b := t.Tips[e[0]], t.Tips[e[1]]
			if commits[a+" "+b] == "" {
				commits[a+" "+b] = h.git("commit-tree", rows[i].Pairs[j].Tree, "-p", a, "-p", b, "-m", "Two-agent replay")
			}
		}
	}
	// Three concurrent queue orders, one worker per choice of the last agent.
	var wg sync.WaitGroup
	for j, e := range edges {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var batch []string
			for _, r := range rows {
				if r.Joint != nil {
					batch = append(batch, commits[r.Tips[e[0]]+" "+r.Tips[e[1]]]+" "+r.Tips[e[2]])
				}
			}
			lane := history{filepath.Join(h.dir, fmt.Sprintf("lane%d", j)), h.mirror + string(os.PathListSeparator) + filepath.Join(h.dir, "objects")}
			must(os.Mkdir(lane.dir, 0700))
			lane.git("init", "--bare", "-q")
			answers := lane.batchMerge(batch)
			pos := 0
			for i := range rows {
				if rows[i].Joint != nil {
					rows[i].Joint[j] = answers[batch[pos]]
					pos++
				}
			}
		}()
	}
	wg.Wait()
	fmt.Println("pair-clean:", clean)
	writeJSON(filepath.Join(out, filepath.Base(c.Source.Project)+".json"), rows)
	return rows
}
