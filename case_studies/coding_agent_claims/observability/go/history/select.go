// Command history replays pinned, public two-parent histories in disposable Git
// object stores. Neither the source mirror nor the user's checkout is updated.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

type source struct{ Project, Tip string }

var sources = []source{
	{"spf13/pflag", "db39167e52b6b5752418474a9c37159ce659f317"},
	{"julienschmidt/httprouter", "484018016424d215c0b87c42f4c9b57d980fbd00"},
	{"google/uuid", "2d3c2a9cc518326daf99a383f07c4d3c44317e4d"},
}

type history struct{ dir, mirror string }
type pair struct {
	Merge, Owner, Topic, Base string
	Left, Right               []string
	Skip                      string `json:",omitempty"`
}
type sample struct {
	Source  source
	Scanned []pair
}

func must(err error) {
	if err != nil {
		panic(err)
	}
}

func openHistory(root, mirrors string, s source) history {
	name := filepath.Base(s.Project)
	h := history{filepath.Join(root, name), filepath.Join(mirrors, name+".git", "objects")}
	must(os.Mkdir(h.dir, 0700))
	h.git("init", "--bare", "-q")
	if h.git("rev-parse", "--verify", s.Tip+"^{commit}") != s.Tip {
		panic("pin missing")
	}
	return h
}

func (h history) command(args ...string) ([]byte, error) {
	return h.input("", args...)
}
func (h history) input(stdin string, args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "git", append([]string{"-c", "core.hooksPath=" + filepath.Join(h.dir, "nohooks"), "-c", "core.autocrlf=false", "-c", "gc.auto=0"}, args...)...)
	cmd.Dir = h.dir
	cmd.Stdin = strings.NewReader(stdin)
	for _, v := range os.Environ() {
		if !strings.HasPrefix(strings.ToUpper(v), "GIT_") {
			cmd.Env = append(cmd.Env, v)
		}
	}
	cmd.Env = append(cmd.Env, "GIT_CONFIG_GLOBAL="+os.DevNull, "GIT_CONFIG_NOSYSTEM=1", "GIT_TERMINAL_PROMPT=0", "GIT_ALTERNATE_OBJECT_DIRECTORIES="+h.mirror, "LC_ALL=C")
	cmd.Env = append(cmd.Env, "GIT_AUTHOR_NAME=Replay", "GIT_COMMITTER_NAME=Replay", "GIT_AUTHOR_EMAIL=lab@example.invalid", "GIT_COMMITTER_EMAIL=lab@example.invalid", "GIT_AUTHOR_DATE=2000-01-01T00:00:00Z", "GIT_COMMITTER_DATE=2000-01-01T00:00:00Z")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	raw, err := cmd.Output()
	if err != nil {
		return raw, fmt.Errorf("git %s: %w: %s", args[0], err, stderr.String())
	}
	return raw, nil
}
func (h history) git(args ...string) string {
	raw, err := h.command(args...)
	must(err)
	return strings.TrimSpace(string(raw))
}

func changes(h history, base, tip string) []string {
	names := h.git("diff", "--no-renames", "--name-only", "-z", base, tip, "--", "*.go")
	if names == "" {
		return nil
	}
	return strings.Split(strings.TrimSuffix(names, "\x00"), "\x00")
}
func production(names []string) bool {
	for _, f := range names {
		if !strings.Contains(f, "/") && strings.HasSuffix(f, ".go") && !strings.HasSuffix(f, "_test.go") {
			return true
		}
	}
	return false
}

// Stop after 12 qualifying merges per project, or exhaustion. Never select
// on conflict, build status or agreement with the recorded resolution.
func selectPairs(h history, s source) sample {
	v := sample{Source: s}
	count := 0
	log := h.git("log", "--first-parent", "--merges", "--max-parents=2", "--format=%H %P", s.Tip)
	for _, line := range strings.Split(log, "\n") {
		ids := strings.Fields(line)
		if len(ids) != 3 {
			panic(line)
		}
		p := pair{Merge: ids[0], Owner: ids[1], Topic: ids[2]}
		p.Base = h.git("merge-base", "--all", p.Owner, p.Topic)
		if strings.Contains(p.Base, "\n") {
			p.Skip = "multiple bases"
		} else if p.Base == p.Owner || p.Base == p.Topic {
			p.Skip = "ancestor"
		} else {
			p.Left = changes(h, p.Base, p.Owner)
			p.Right = changes(h, p.Base, p.Topic)
			if !production(p.Left) || !production(p.Right) {
				p.Skip = "no two-sided root Go edit"
			}
		}
		v.Scanned = append(v.Scanned, p)
		if p.Skip == "" {
			count++
			if count == 12 {
				break
			}
		}
	}
	return v
}
func writeJSON(path string, v any) {
	data, err := json.MarshalIndent(v, "", "  ")
	must(err)
	must(os.WriteFile(path, append(data, '\n'), 0644))
}
