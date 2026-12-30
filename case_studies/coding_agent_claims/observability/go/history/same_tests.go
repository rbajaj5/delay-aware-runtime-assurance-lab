package main

import (
	"archive/tar"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"
)

type suiteSpec struct{ Package, Pattern, Module string }

func spec(name, file string) suiteSpec {
	switch name {
	case "go":
		return suiteSpec{"api_tests", "^Test_marshal_indent_map$", "."}
	case "fiber":
		return suiteSpec{".", "^Test_Ctx_SendFile", "."}
	case "prometheus":
		switch file {
		case "cmd/prometheus/main.go":
			return suiteSpec{"cmd/prometheus", "^Test(SetFeatureListOptions|ComputeExternalURL|FailedStartupExitCode|WALSegmentSizeBounds|ModeSpecificFlags)", "."}
		case "scrape/scrape.go":
			return suiteSpec{"scrape", "^TestScrapePoolReload", "."}
		case "tsdb/querier.go":
			return suiteSpec{"tsdb", "^TestBlockQuerier$", "."}
		}
	case "etcd":
		switch file {
		case "etcdmain/config.go":
			return suiteSpec{"etcdmain", "^TestConfigParsing", "legacy"}
		case "etcdserver/server.go":
			return suiteSpec{"etcdserver", "^Test(DoLocalAction|ApplyRequest|DoBadLocalAction)", "legacy"}
		case "server/etcdserver/server.go":
			return suiteSpec{"server/etcdserver", "^Test(DoLocalAction|ApplyRequest|DoBadLocalAction)", "server"}
		case "server/storage/mvcc/kvstore_compaction.go":
			return suiteSpec{"server/storage/mvcc", "^Test(ScheduleCompaction|CompactAllAndRestore)$", "server"}
		}
	}
	panic("no suite for " + name + " " + file)
}

func (h history) exportTree(tree, dir string) {
	data, err := h.command("archive", "--format=tar", tree)
	must(err)
	tr := tar.NewReader(bytes.NewReader(data))
	for {
		e, err := tr.Next()
		if err == io.EOF {
			return
		}
		must(err)
		if e.Typeflag != tar.TypeReg {
			continue
		}
		n := filepath.FromSlash(e.Name)
		if !filepath.IsLocal(n) || strings.ContainsAny(e.Name, "\\:") || strings.Contains("/"+strings.ToLower(e.Name)+"/", "/.git/") {
			panic("unsafe archive path")
		}
		p := filepath.Join(dir, n)
		must(os.MkdirAll(filepath.Dir(p), 0700))
		f, err := os.OpenFile(p, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0600)
		must(err)
		_, err = io.Copy(f, tr)
		must(f.Close())
		must(err)
	}
}

type evaluation struct {
	Observations            map[string]string `json:",omitempty"`
	Generated               string            `json:",omitempty"`
	Cases                   []string          `json:",omitempty"`
	Failures                []string          `json:",omitempty"`
	HitLines                []int             `json:",omitempty"`
	Tree, Function          string
	Suite                   suiteSpec
	Status                  string
	Passed, Failed, Skipped []string `json:",omitempty"`
	Covered, Blocks         int
}
type observation struct {
	Group int
	Cells [7]string
}
type runBook struct {
	Source            source
	Go, Git, OS, Arch string
	Groups            []observation
	Checks            map[string]evaluation
}

// Count instrumented source blocks inside the declaration, not package coverage.
func coverage(dir, profile string, ev *evaluation) {
	data, err := os.ReadFile(profile)
	if err != nil {
		return
	}
	file, fn, _ := strings.Cut(ev.Function, ":")
	fs := token.NewFileSet()
	f, err := parser.ParseFile(fs, filepath.Join(dir, file), nil, parser.SkipObjectResolution)
	must(err)
	for _, d := range f.Decls {
		x, ok := d.(*ast.FuncDecl)
		if !ok || x.Body == nil {
			continue
		}
		key := x.Name.Name
		if x.Recv != nil {
			var recv bytes.Buffer
			must(format.Node(&recv, fs, x.Recv.List[0].Type))
			key = "(" + recv.String() + ")." + key
		}
		if key != fn {
			continue
		}
		start, end := fs.Position(x.Body.Pos()).Line, fs.Position(x.Body.End()).Line
		for _, line := range strings.Split(string(data), "\n") {
			path, rest, found := strings.Cut(line, ":")
			if !found || !strings.HasSuffix(path, "/"+filepath.Base(file)) {
				continue
			}
			var a, b, c, d, n, v int
			if _, err := fmt.Sscanf(rest, "%d.%d,%d.%d %d %d", &a, &b, &c, &d, &n, &v); err != nil {
				continue
			}
			if a >= start && c <= end && n > 0 {
				ev.Blocks++
				if v > 0 {
					ev.Covered++
					if ev.Generated != "" {
						for lineNo := a; lineNo <= c; lineNo++ {
							ev.HitLines = append(ev.HitLines, lineNo)
						}
					}
				}
			}
		}
	}
}

func (h history) suite(root, cache string, ev evaluation, fetch bool, limit time.Duration, generated []byte) evaluation {
	work, err := os.MkdirTemp(root, "s-")
	must(err)
	defer os.RemoveAll(work)
	dir := work
	legacy := ev.Suite.Module == "legacy"
	if legacy {
		dir = filepath.Join(work, "src", "github.com", "coreos", "etcd")
	}
	h.exportTree(ev.Tree, dir)
	if ev.Generated != "" {
		if len(generated) == 0 {
			panic("missing generated test")
		}
		f, err := os.OpenFile(filepath.Join(dir, ev.Suite.Package, "zz_queue_target_test.go"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		must(err)
		_, err = f.Write(generated)
		must(err)
		must(f.Close())
	}
	ctx, cancel := context.WithTimeout(context.Background(), limit)
	defer cancel()
	profile := filepath.Join(work, "blocks.out")
	args := []string{"test", "-vet=off", "-count=1", "-timeout=90s", "-json", "-buildvcs=false", "-coverprofile=" + profile, "-run", ev.Suite.Pattern}
	proxy := "off"
	if ev.Suite.Package == "api_tests" {
		args = append(args, "-coverpkg=github.com/json-iterator/go")
	}
	if fetch {
		args = []string{"list", "-deps", "-test", "-buildvcs=false"}
		proxy = "https://proxy.golang.org"
	}
	if !legacy {
		args = append(args, "-mod=readonly")
	}
	cmd := exec.CommandContext(ctx, filepath.Join(runtime.GOROOT(), "bin", "go"), append(args, ".")...)
	cmd.Dir = filepath.Join(dir, ev.Suite.Package)
	for _, k := range []string{"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "GOCACHE"} {
		if v, ok := os.LookupEnv(k); ok {
			cmd.Env = append(cmd.Env, k+"="+v)
		}
	}
	cmd.Env = append(cmd.Env, "CGO_ENABLED=0", "GOMAXPROCS=4", "GOENV=off", "GOWORK=off", "GOTOOLCHAIN=local", "GOMODCACHE="+cache, "GOPROXY="+proxy, "GOFLAGS=-modcacherw", "GOPRIVATE=", "GOVCS=*:off")
	if legacy {
		cmd.Env = append(cmd.Env, "GO111MODULE=off", "GOPATH="+work+string(os.PathListSeparator)+filepath.Join(dir, "Godeps", "_workspace"))
	}
	out, err := cmd.CombinedOutput()
	ev.Status = "unavailable"
	if ctx.Err() != nil {
		ev.Status = "timeout"
		return ev
	}
	if fetch && err == nil {
		ev.Status = "resolved"
		return ev
	}
	ok := false
	if !fetch {
		for _, line := range bytes.Split(out, []byte{'\n'}) {
			var v struct{ Test, Action, Output string }
			if json.Unmarshal(line, &v) != nil {
				continue
			}
			if strings.Contains(v.Test, "/") {
				if ev.Generated != "" {
					if _, tags, ok := strings.Cut(v.Output, "queue-tags "); ok {
						if ev.Observations == nil {
							ev.Observations = map[string]string{}
						}
						ev.Observations[v.Test] = strings.TrimSpace(tags)
					}
					switch v.Action {
					case "pass":
						ev.Cases = append(ev.Cases, v.Test)
					case "fail":
						ev.Failures = append(ev.Failures, v.Test)
					case "skip":
						ev.Skipped = append(ev.Skipped, v.Test)
					}
				}
				continue
			}
			if v.Test == "" {
				if v.Action == "pass" {
					ok = true
				}
				continue
			}
			switch v.Action {
			case "pass":
				ev.Passed = append(ev.Passed, v.Test)
			case "skip":
				ev.Skipped = append(ev.Skipped, v.Test)
			case "fail":
				ev.Failed = append(ev.Failed, v.Test)
			}
		}
		coverage(dir, profile, &ev)
		slices.Sort(ev.HitLines)
		ev.HitLines = slices.Compact(ev.HitLines)
		if err == nil && ok && len(ev.Passed) > 0 {
			ev.Status = "pass"
		} else if len(ev.Failed) > 0 {
			ev.Status = "failed"
		} else if bytes.Contains(out, []byte("fatal error: invalid pointer found on stack")) {
			ev.Status = "runtime-abort"
		} else if ok {
			ev.Status = "no-tests"
		}
	}
	if ev.Status == "unavailable" || ev.Status == "failed" {
		must(os.WriteFile(filepath.Join(filepath.Dir(cache), "diag-"+ev.Tree+".txt"), out, 0600))
		fmt.Printf("%s: diagnostic in ignored cache\n", ev.Tree[:9])
	}
	slices.Sort(ev.Passed)
	slices.Sort(ev.Cases)
	slices.Sort(ev.Failures)
	return ev
}

func runSame(root, mirrors, out, name string, workers int, fetch bool, retry, only string, targeted bool) {
	h, meta, rs := screenOverlap(root, mirrors, out, name)
	book := runBook{meta.Source, runtime.Version(), h.git("--version"), runtime.GOOS, runtime.GOARCH, nil, map[string]evaluation{}}
	var prior runBook
	limit := 6 * time.Minute
	if retry != "" {
		data, err := os.ReadFile(retry)
		must(err)
		must(json.Unmarshal(data, &prior))
		if prior.Source != book.Source || prior.Go != book.Go || prior.OS != book.OS || prior.Arch != book.Arch {
			panic("retry environment drift")
		}
		limit = 16 * time.Minute
	}
	tips := map[string]string{}
	for _, l := range strings.Split(h.git("log", "--format=%H %T", meta.Source.Tip), "\n") {
		v := strings.Fields(l)
		tips[v[0]] = v[1]
	}
	type job struct {
		key  string
		eval evaluation
	}
	jobs := make(chan job, len(rs)*7)
	sources := map[string][]byte{}
	if targeted {
		limit = 16 * time.Minute
	}
	seen := map[string]bool{}
	keep := map[int]bool{}
	if only != "" {
		for _, v := range strings.Split(only, ",") {
			n, err := strconv.Atoi(v)
			must(err)
			if n < 1 || n > len(rs) {
				panic("group out of bounds")
			}
			keep[n] = true
		}
	}
	for i, r := range rs {
		if r.Joint == nil {
			continue
		}
		ids := cells(r, tips)
		fn := meta.Functions[i][0]
		file, _, _ := strings.Cut(fn, ":")
		if targeted && keep[i+1] {
			src := h.generate(fn, ids[6])
			if old := sources[fn]; old != nil && !bytes.Equal(old, src) {
				panic("test source drift")
			}
			sources[fn] = src
			must(os.WriteFile(filepath.Join(out, fmt.Sprintf("group-%02d.go.txt", i+1)), src, 0600))
			writeJSON(filepath.Join(out, fmt.Sprintf("lines-%02d.json", i+1)), h.addedLines(ids, file))
		}
		item := observation{Group: i + 1}
		for j, id := range ids {
			key := id + " " + fn
			item.Cells[j] = key
			if seen[key] || (retry != "" && prior.Checks[key].Status != "timeout") || (only != "" && !keep[i+1]) {
				continue
			}
			seen[key] = true
			ev := evaluation{Tree: id, Function: fn, Suite: spec(name, file)}
			if targeted {
				ev.Generated = sourceID(sources[fn])
				ev.Suite.Pattern = "^TestQueueTarget$"
			}
			jobs <- job{key, ev}
		}
		book.Groups = append(book.Groups, item)
	}
	close(jobs)
	done := make(chan job)
	cache := filepath.Join(filepath.Dir(mirrors), "gomod")
	for range workers {
		go func() {
			for j := range jobs {
				j.eval = h.suite(root, cache, j.eval, fetch, limit, sources[j.eval.Function])
				done <- j
			}
		}()
	}
	counts := map[string]int{}
	fmt.Println("scheduled:", len(seen), "workers:", workers)
	for range seen {
		j := <-done
		book.Checks[j.key] = j.eval
		counts[j.eval.Status]++
		fmt.Println(name, len(book.Checks), "/", len(seen), counts, j.eval.Covered, j.eval.Blocks)
		writeJSON(filepath.Join(out, "checks.json"), book)
	}
}
