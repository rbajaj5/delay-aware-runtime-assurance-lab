package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"math/bits"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
)

var large = map[string]source{
	"compress":   {"klauspost/compress", "ba49eb8291791805be9fc1f0a63f3fc9322e74f1"},
	"gin":        {"gin-gonic/gin", "83c3daf63456e7c05774e27678c345cad2f11a8d"},
	"validator":  {"go-playground/validator", "ac401e613143ada3023fab90a2d777d603501da4"},
	"fiber":      {"gofiber/fiber", "3823fc369894280029eba5a4979330610688b50a"},
	"go-yaml":    {"goccy/go-yaml", "edee2f91616c6d73112a13e7c0dbde72ce938877"},
	"mysql":      {"go-sql-driver/mysql", "ecd0b6f093c6713588a52e27eae1216098146ed5"},
	"go":         {"json-iterator/go", "71ac16282d122fdd1e3a6d3e7f79b79b4cc3b50e"},
	"testify":    {"stretchr/testify", "87a7b9d57689f6579db2da795ab8deeab29cb724"},
	"prometheus": {"prometheus/prometheus", "6aea7b8faf8afab2bc49c1466eb2978a8523ca48"},
	"go-git":     {"go-git/go-git", "fbc7276a924ced83560e1fbfea964c282b87372e"},
	"etcd":       {"etcd-io/etcd", "ebc79446e22b1771bc940bc5833cb7f5ecf01383"},
}

type graph struct {
	names []string
	idx   map[string]int
	reach [][]uint64
}

// Ancestors in child-before-parent order. A unique best base must
// dominate every other common ancestor, not just be first in the walk.
func ancestry(log string) graph {
	g := graph{idx: map[string]int{}}
	lines := strings.Split(log, "\n")
	for i, row := range lines {
		id := strings.Fields(row)[0]
		g.names = append(g.names, id)
		g.idx[id] = i
	}
	g.reach = make([][]uint64, len(lines))
	for i := len(lines) - 1; i >= 0; i-- {
		b := make([]uint64, (len(lines)+63)/64)
		b[i/64] |= 1 << (i % 64)
		for _, p := range strings.Fields(lines[i])[1:] {
			j, ok := g.idx[p]
			if !ok || j <= i {
				panic("incomplete graph")
			}
			for k, v := range g.reach[j] {
				b[k] |= v
			}
		}
		g.reach[i] = b
	}
	return g
}

func (g graph) base(a, b int) int {
	best := -1
	for k, x := range g.reach[a] {
		common := x & g.reach[b][k]
		if common == 0 {
			continue
		}
		if best < 0 {
			best = 64*k + bits.TrailingZeros64(common)
			if best == a || best == b {
				return -1
			}
		}
		if common&^g.reach[best][k] != 0 {
			return -1
		}
	}
	return best
}

type bodyHashes map[string][32]byte

func functionBodies(src []byte) bodyHashes {
	fs := token.NewFileSet()
	f, err := parser.ParseFile(fs, "body.go", src, parser.SkipObjectResolution)
	if err != nil {
		return nil
	}
	result := bodyHashes{}
	for _, d := range f.Decls {
		fn, ok := d.(*ast.FuncDecl)
		if !ok || fn.Body == nil || fn.Name.Name == "init" || fn.Name.Name == "_" {
			continue
		}
		key := fn.Name.Name
		if fn.Recv != nil {
			var recv bytes.Buffer
			must(format.Node(&recv, fs, fn.Recv.List[0].Type))
			key = "(" + recv.String() + ")." + key
		}
		var code bytes.Buffer
		must(format.Node(&code, fs, fn.Body))
		result[key] = sha256.Sum256(code.Bytes())
	}
	return result
}

type shared struct {
	Source                                         source
	Commits, Merges, Files, CommonFile, Unreadable int
	Groups                                         []triple
	Functions                                      [][]string
}

func (h history) loadBodies(keys []string) (map[string]bodyHashes, int) {
	values := map[string]bodyHashes{}
	var mu sync.Mutex
	var wg sync.WaitGroup
	q := make(chan []string, 6)
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for batch := range q {
				data, err := h.input(strings.Join(batch, "\n")+"\n", "cat-file", "--batch")
				must(err)
				local := map[string]bodyHashes{}
				for _, key := range batch {
					header, rest, found := bytes.Cut(data, []byte{'\n'})
					if !found {
						panic("missing cat-file response")
					}
					data = rest
					if bytes.HasSuffix(header, []byte(" missing")) {
						local[key] = nil
						continue
					}
					var digest, kind string
					var n int
					if _, err := fmt.Sscanf(string(header), "%s %s %d", &digest, &kind, &n); err != nil || kind != "blob" {
						panic("bad blob")
					}
					local[key] = functionBodies(data[:n])
					data = data[n+1:]
				}
				mu.Lock()
				for key, b := range local {
					values[key] = b
				}
				mu.Unlock()
			}
		}()
	}
	for i := 0; i < len(keys); i += 120 {
		q <- keys[i:min(len(keys), i+120)]
	}
	close(q)
	wg.Wait()
	missing := 0
	for _, val := range values {
		if val == nil {
			missing++
		}
	}
	return values, missing
}

func changedTogether(t triple, file string, cache map[string]bodyHashes) []string {
	var hits []string
	for key := range cache[t.Tips[0]+":"+file] {
		ok := true
		for j, e := range edges {
			a, oa := cache[t.Tips[e[0]]+":"+file][key]
			b, ob := cache[t.Tips[e[1]]+":"+file][key]
			c, oc := cache[t.Bases[j]+":"+file][key]
			if !oa || !ob || !oc || a == b || a == c || b == c {
				ok = false
				break
			}
		}
		if ok {
			hits = append(hits, file+":"+key)
		}
	}
	slices.Sort(hits)
	return hits
}

func screenOverlap(root, mirrors, out, name string) (history, shared, []trial) {
	s, ok := large[name]
	if !ok {
		panic("unknown large project")
	}
	h := openHistory(root, mirrors, s)
	g := ancestry(h.git("rev-list", "--topo-order", "--parents", s.Tip))
	stat := shared{Source: s, Commits: len(g.names)}
	raw := h.git("log", "--first-parent", "--merges", "--max-parents=2", "--format=@%H %P", "--no-renames", "--diff-merges=first-parent", "--name-only", s.Tip)
	byFile := map[string][]int{}
	tip := -1
	for _, v := range strings.Split(raw, "\n") {
		if strings.HasPrefix(v, "@") && len(v) == 123 && len(strings.Fields(v)) == 3 {
			var found bool
			tip, found = g.idx[strings.Fields(v)[2]]
			if !found {
				panic("missing topic")
			}
			stat.Merges++
			continue
		}
		if !strings.HasSuffix(v, ".go") || strings.HasSuffix(v, "_test.go") || strings.HasSuffix(v, ".pb.go") || strings.Contains("/"+v, "/vendor/") || strings.Contains("/"+v, "/testdata/") {
			continue
		}
		if tip < 0 {
			panic("missing merge header")
		}
		if !slices.Contains(byFile[v], tip) {
			byFile[v] = append(byFile[v], tip)
		}
	}
	stat.Files = len(byFile)
	files := make([]string, 0, len(byFile))
	for f := range byFile {
		files = append(files, f)
	}
	slices.Sort(files)
	candidates := map[triple][]string{}
	var order []triple
	keys := map[string]bool{}
	for _, f := range files {
		list := byFile[f]
		if len(list) < 3 {
			continue
		}
		for i, a := range list {
			for j := i + 1; j < len(list); j++ {
				b := list[j]
				ab := g.base(a, b)
				if ab < 0 {
					continue
				}
				for _, c := range list[j+1:] {
					ac, bc := g.base(a, c), g.base(b, c)
					if ac < 0 || bc < 0 {
						continue
					}
					t := triple{[3]string{g.names[a], g.names[b], g.names[c]}, [3]string{g.names[ab], g.names[ac], g.names[bc]}}
					if candidates[t] == nil {
						order = append(order, t)
					}
					candidates[t] = append(candidates[t], f)
					for _, k := range [6]int{a, b, c, ab, ac, bc} {
						keys[g.names[k]+":"+f] = true
					}
				}
			}
		}
	}
	stat.CommonFile = len(order)
	fmt.Println(name, stat.Commits, stat.Merges, len(order), "file triples,", len(keys), "blobs")
	var blobs []string
	for k := range keys {
		blobs = append(blobs, k)
	}
	cache, missing := h.loadBodies(blobs)
	stat.Unreadable = missing
	for _, t := range order {
		var matched []string
		for _, f := range candidates[t] {
			matched = append(matched, changedTogether(t, f, cache)...)
		}
		if len(matched) == 0 {
			continue
		}
		stat.Groups = append(stat.Groups, t)
		stat.Functions = append(stat.Functions, matched)
	}
	fmt.Println("overlap", len(stat.Groups))
	writeJSON(filepath.Join(out, "shared.json"), stat)
	rows := h.batch(cohort{Source: s, Groups: stat.Groups}, out)
	lane := history{filepath.Join(h.dir, "lane0"), h.mirror + string(os.PathListSeparator) + filepath.Join(h.dir, "objects")}
	if len(rows) > 0 {
		writeJSON(filepath.Join(out, "effects.json"), lane.effects(stat, rows))
	}
	return lane, stat, rows
}

// A branch may edit a function yet add nothing to the merged body. Compare
// the actual ABC body against each leave-one-out tree, not whole-repo hashes.
func (h history) effects(stat shared, rows []trial) [][4]string {
	var keys []string
	for i, r := range rows {
		if len(stat.Functions[i]) != 1 || r.Joint == nil || r.Joint[0].Tree == "" {
			panic("need one shared body and a clean joint tree")
		}
		file, _, _ := strings.Cut(stat.Functions[i][0], ":")
		for _, x := range []outcome{r.Pairs[0], r.Pairs[1], r.Pairs[2], r.Joint[0]} {
			keys = append(keys, x.Tree+":"+file)
		}
	}
	objs, missing := h.loadBodies(keys)
	if missing != 0 {
		panic("could not parse merged files")
	}
	entries := make([][4]string, len(rows))
	for i := range rows {
		_, name, _ := strings.Cut(stat.Functions[i][0], ":")
		for j := range entries[i] {
			hash, ok := objs[keys[4*i+j]][name]
			if !ok {
				panic("missing merged function")
			}
			entries[i][j] = fmt.Sprintf("%x", hash)
		}
	}
	return entries
}
