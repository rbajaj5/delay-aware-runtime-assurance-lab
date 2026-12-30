package main

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/sha256"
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
	"strings"
	"time"
)

type testResult struct {
	Status   string
	Tests    []string
	Skipped  []string `json:",omitempty"`
	Problems []string `json:",omitempty"`
}
type snapshot struct {
	Checks    testResult
	Functions map[string]string
}

func digest(file string, data []byte, out map[string]string) {
	fs := token.NewFileSet()
	f, err := parser.ParseFile(fs, file, data, 0)
	must(err)
	for _, decl := range f.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok {
			continue
		}
		key := file + ":" + fn.Name.Name
		if fn.Recv != nil {
			var rec bytes.Buffer
			must(format.Node(&rec, fs, fn.Recv.List[0].Type))
			key += "@" + rec.String()
		}
		var b bytes.Buffer
		must(format.Node(&b, fs, fn))
		// Preserve file identity. Multiple init functions keep source order.
		out[key] = fmt.Sprintf("%x", sha256.Sum256([]byte(out[key]+b.String())))
	}
}

func lost(base, parent, merged map[string]string) []string {
	var lost []string
	for name, v := range parent {
		if base[name] != v && merged[name] != v {
			lost = append(lost, name)
		}
	}
	for name := range base {
		if parent[name] == "" && merged[name] != "" {
			lost = append(lost, name)
		}
	}
	slices.Sort(lost)
	return lost
}

func absent(a, b, c []string) []string {
	var missing []string
	for _, n := range append(slices.Clone(a), b...) {
		if !slices.Contains(c, n) {
			missing = append(missing, n)
		}
	}
	slices.Sort(missing)
	return slices.Compact(missing)
}

// Extract only regular Go files from the package root. No untrusted tar
// paths, hooks, local replaces, checkout filters or toolchain downloads.
func (h history) inspect(project, ref string, test bool) snapshot {
	dir, err := os.MkdirTemp("", "ghistory-")
	must(err)
	defer os.RemoveAll(dir)
	snap := snapshot{Functions: map[string]string{}}
	h.extract(ref, dir, snap.Functions, func(string) bool { return test })
	if test {
		snap.Checks = runTests(dir, project)
	}
	return snap
}

func (h history) extract(ref, dir string, functions map[string]string, keep func(string) bool) {
	data, err := h.command("archive", "--format=tar", ref, "--", "*.go")
	must(err)
	tr := tar.NewReader(bytes.NewReader(data))
	for {
		entry, err := tr.Next()
		if err == io.EOF {
			break
		}
		must(err)
		n := entry.Name
		if strings.Contains(n, "/") || !strings.HasSuffix(n, ".go") {
			continue
		}
		if entry.Typeflag != tar.TypeReg || !filepath.IsLocal(n) || filepath.Base(n) != n || strings.ContainsAny(n, "\\:") {
			panic(n)
		}
		src, err := io.ReadAll(tr)
		must(err)
		if functions != nil {
			digest(n, src, functions)
		}
		if keep(n) {
			must(os.WriteFile(filepath.Join(dir, n), src, 0600))
		}
	}
}

func runTests(dir, project string) testResult {
	return testPackage(dir, project, "", false)
}
func testPackage(dir, project, extra string, skipVet bool) testResult {
	return exercise(dir, project, extra, skipVet, false)
}

func exercise(dir, project, extra string, skipVet, plain bool) testResult {
	must(os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module github.com/"+project+"\n\ngo 1.22\n"+extra), 0600))
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
	defer cancel()
	binary := "go"
	if runtime.GOOS == "windows" {
		binary += ".exe"
	}
	args := []string{"test", "-count=1", "-timeout=30s", "-buildvcs=false", "-json"}
	if skipVet {
		args = append(args, "-vet=off")
	}
	if plain {
		args = []string{"test", "-c", "-vet=off", "-buildvcs=false", "-o", "suite.exe", "-json"}
	}
	cmd := exec.CommandContext(ctx, filepath.Join(runtime.GOROOT(), "bin", binary), append(args, ".")...)
	cmd.Dir = dir
	for _, key := range []string{"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "GOCACHE"} {
		if v, ok := os.LookupEnv(key); ok {
			cmd.Env = append(cmd.Env, key+"="+v)
		}
	}
	cmd.Env = append(cmd.Env, "CGO_ENABLED=0", "GOWORK=off", "GOPROXY=off", "GOSUMDB=off", "GOTOOLCHAIN=local", "GOENV=off", "GOMAXPROCS=3")
	out, err := cmd.CombinedOutput()
	if plain && err == nil {
		return noFlags(ctx, dir, cmd.Env)
	}
	if ctx.Err() != nil {
		return testResult{Status: "unavailable", Problems: []string{"test process deadline exceeded"}}
	}
	check := testResult{Status: "unavailable"}
	done := false
	for _, line := range bytes.Split(out, []byte{'\n'}) {
		var v struct{ Test, Action, Output string }
		if json.Unmarshal(line, &v) != nil {
			continue
		}
		if v.Test == "TestJointRegistration" && v.Action == "output" && strings.Contains(v.Output, "registration error:") && len(check.Problems) == 0 {
			check.Problems = append(check.Problems, strings.TrimSpace(v.Output))
		}
		if v.Test == "" {
			if v.Action == "pass" {
				done = true
			}
			if err != nil && len(check.Problems) < 3 && (v.Action == "build-output" || v.Action == "output") && strings.Contains(v.Output, ".go:") && !strings.Contains(v.Output, dir) {
				check.Problems = append(check.Problems, strings.TrimSpace(v.Output))
			}
			continue
		}
		if strings.Contains(v.Test, "/") {
			continue
		}
		switch v.Action {
		case "pass":
			check.Tests = append(check.Tests, v.Test)
		case "skip":
			check.Skipped = append(check.Skipped, v.Test)
		case "fail":
			check.Problems = append(check.Problems, v.Test)
			check.Status = "failed"
		}
	}
	if done && err == nil && len(check.Tests) > 0 {
		check.Status = "pass"
		check.Problems = nil
	}
	if check.Status == "unavailable" && len(check.Problems) == 0 {
		check.Problems = []string{"no completed package or named failure"}
	}
	slices.Sort(check.Tests)
	return check
}
