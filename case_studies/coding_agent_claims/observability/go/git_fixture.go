package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

// All commands operate on known fixture files under a new temporary root.
// Ignore enclosing worktrees, global Git filters/hooks, and Go workspaces.
type repo string

func (r repo) command(program string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	if program == "git" {
		args = append([]string{"-c", "core.hooksPath=" + filepath.Join(string(r), ".no-hooks"), "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "-c", "gc.auto=0"}, args...)
	}
	cmd := exec.CommandContext(ctx, program, args...)
	cmd.Dir = string(r)
	for _, v := range os.Environ() {
		key, _, _ := strings.Cut(strings.ToUpper(v), "=")
		if strings.HasPrefix(key, "GIT_") || key == "GOWORK" || key == "GOFLAGS" || key == "GOPROXY" || key == "GOTOOLCHAIN" || key == "GOENV" || key == "CGO_ENABLED" {
			continue
		}
		cmd.Env = append(cmd.Env, v)
	}
	cmd.Env = append(cmd.Env, "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL="+os.DevNull, "GIT_TERMINAL_PROMPT=0",
		"GIT_AUTHOR_NAME=Fixture", "GIT_AUTHOR_EMAIL=fixture@example.invalid", "GIT_COMMITTER_NAME=Fixture", "GIT_COMMITTER_EMAIL=fixture@example.invalid",
		"GIT_AUTHOR_DATE=2000-01-01T00:00:00Z", "GIT_COMMITTER_DATE=2000-01-01T00:00:00Z",
		"GOENV=off", "GOWORK=off", "GOPROXY=off", "GOTOOLCHAIN=local", "CGO_ENABLED=0", "LC_ALL=C")
	out, err := cmd.CombinedOutput()
	if ctx.Err() != nil {
		return "", ctx.Err()
	}
	return strings.TrimSpace(string(out)), err
}
func (r repo) git(args ...string) (string, error) {
	out, err := r.command("git", args...)
	if err != nil {
		return "", fmt.Errorf("git %s: %w: %s", args[0], err, out)
	}
	return out, nil
}
func (r repo) write(name string, data []byte) error {
	return os.WriteFile(filepath.Join(string(r), name), data, 0600)
}
func (r repo) install(names ...string) error {
	for _, name := range names {
		data, err := sourceFiles.ReadFile("testdata/dispatch/" + name)
		if err != nil {
			return err
		}
		if err = r.write(name, data); err != nil {
			return err
		}
	}
	return nil
}
func (r repo) commit(name string) (string, error) {
	if _, err := r.git("commit", "-q", "-m", name); err != nil {
		return "", err
	}
	return r.git("rev-parse", "HEAD")
}

type checks struct {
	Builds bool            `json:"builds"`
	Pass   map[string]bool `json:"tests"`
	Notes  []string        `json:"notes,omitempty"`
}

// Parse the actual go test stream. A broken fixture is distinct from a
// toolchain failure; only expected compiler diagnostics count as evidence.
func (r repo) test(required ...string) (checks, error) {
	binary := "go"
	if runtime.GOOS == "windows" {
		binary += ".exe"
	}
	out, err := r.command(filepath.Join(runtime.GOROOT(), "bin", binary), "test", "-buildvcs=false", "-count=1", "-json", ".")
	result := checks{Builds: true, Pass: map[string]bool{}}
	for _, msg := range []string{"Limit redeclared in this block", "undefined: Limit", "undefined: Jitter", "undefined: Backoff"} {
		if err != nil && strings.Contains(out, msg) {
			result.Builds = false
			result.Notes = []string{msg}
			return result, nil
		}
	}
	done, failed := false, false
	for _, line := range strings.Split(out, "\n") {
		var item struct{ Test, Action, Output string }
		if json.Unmarshal([]byte(line), &item) != nil {
			continue
		}
		if item.Action == "output" && strings.Contains(item.Output, "_test.go:") {
			result.Notes = append(result.Notes, strings.TrimSpace(item.Output))
		}
		if item.Action != "pass" && item.Action != "fail" {
			continue
		}
		if item.Test == "" {
			done = true
			failed = item.Action == "fail"
			continue
		}
		result.Pass[item.Test] = item.Action == "pass"
	}
	if !done || failed != (err != nil) {
		return result, fmt.Errorf("go test infrastructure error: %v: %s", err, out)
	}
	for _, name := range required {
		if _, ok := result.Pass[name]; !ok {
			return result, fmt.Errorf("missing test %s: %s", name, out)
		}
	}
	return result, nil
}

func (c checks) all() bool {
	if !c.Builds || len(c.Pass) == 0 {
		return false
	}
	for _, pass := range c.Pass {
		if !pass {
			return false
		}
	}
	return true
}
func (c checks) suite() bool {
	return c.Builds && c.Pass["TestRetryBudget"] && c.Pass["TestQueue"] && c.Pass["TestOrdinaryRoute"]
}

type branchResult struct {
	SHA    string `json:"commit"`
	Before checks `json:"base_with_intent"`
	Checks checks `json:"checks"`
}

func (r repo) edit(who string, patch change) (branchResult, error) {
	var result branchResult
	// Demonstrate that the behavioral assertion discriminates the proposed
	// edit from its base. For new functions the symbol is absent on the base.
	if err := r.write("intent_"+who+"_test.go", patch.intentTest(who)); err != nil {
		return result, err
	}
	before, err := r.test("TestIntent" + who)
	if err != nil {
		return result, err
	}
	if before.Builds != (patch.Before != "") || before.Pass["TestIntent"+who] || (before.Builds && !before.suite()) {
		return result, fmt.Errorf("invalid base control for %s: %+v", who, before)
	}
	result.Before = before
	var base []byte
	if patch.Before != "" {
		data, err := os.ReadFile(filepath.Join(string(r), patch.File))
		if err != nil {
			return result, err
		}
		base = data
	}
	code, err := patch.apply(base)
	if err != nil {
		return result, err
	}
	if bytes.Equal(code, base) {
		return result, errors.New("empty edit")
	}
	if err = r.write(patch.File, code); err != nil {
		return result, err
	}
	if _, err = r.git("add", "--", patch.File); err != nil {
		return result, err
	}
	if result.SHA, err = r.commit("Writer " + who); err != nil {
		return result, err
	}
	if err = r.install("contract_test.go"); err != nil {
		return result, err
	}
	result.Checks, err = r.test("TestIntent"+who, "TestFullQueue")
	if err != nil {
		return result, err
	}
	if !result.Checks.all() || !result.Checks.suite() {
		return result, fmt.Errorf("branch %s failed in isolation: %+v", who, result.Checks)
	}
	return result, nil
}

func (r repo) merge(a string) (string, []string, error) {
	out, err := r.command("git", "merge", "--no-ff", "--no-edit", a)
	if err != nil {
		var exit *exec.ExitError
		if errors.As(err, &exit) && exit.ExitCode() == 1 {
			names, inspectErr := r.git("diff", "--name-only", "--diff-filter=U")
			if inspectErr == nil && names != "" {
				return "", strings.Split(names, "\n"), nil
			}
		}
		return "", nil, fmt.Errorf("git merge failed: %w: %s", err, out)
	}
	sha, err := r.git("rev-parse", "HEAD")
	return sha, nil, err
}
