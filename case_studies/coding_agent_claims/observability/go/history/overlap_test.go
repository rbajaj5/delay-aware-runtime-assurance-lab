package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestIncomparableAndUnique(t *testing.T) {
	g := ancestry("a l r\nb r l\nl base\nr base\nbase")
	if g.base(0, 1) != -1 || g.base(0, 2) != -1 || g.base(2, 3) != 4 {
		t.Fatal("bad ancestry or criss-cross")
	}
	// Verify cross-word bit numbering for histories larger than 64 commits.
	g = ancestry("a z\nb z\n" + strings.Repeat("filler\n", 64) + "z")
	if g.base(0, 1) != 66 {
		t.Fatal("lost high bit")
	}
}

func TestRequireSameReceiverAndBody(t *testing.T) {
	cache := map[string]bodyHashes{}
	tr := triple{[3]string{"a", "b", "c"}, [3]string{"o", "o", "o"}}
	for _, k := range []string{"a", "b", "c", "o"} {
		cache[k+":f.go"] = functionBodies([]byte("package p\nfunc(r *T) F(){call(" + k + ")}\nfunc (r U) F(){call(x)}"))
	}
	if r := changedTogether(tr, "f.go", cache); len(r) != 1 || r[0] != "f.go:(*T).F" {
		t.Fatal(r)
	}
	cache["c:f.go"] = functionBodies([]byte("package p\nfunc(r *T) F() { call( o ) }"))
	if len(changedTogether(tr, "f.go", cache)) > 0 {
		t.Fatal("whitespace-only change")
	}
}

func TestBlockAttribution(t *testing.T) {
	dir := t.TempDir()
	must(os.WriteFile(filepath.Join(dir, "x.go"), []byte("package x\nfunc(r *T) F(){\na()\n}\nfunc F(){ b() }\n"), 0600))
	profile := filepath.Join(dir, "cover")
	must(os.WriteFile(profile, []byte("mode: set\nmod/x.go:2.14,3.4 1 1\nmod/x.go:3.1,3.4 1 0\nmod/x.go:5.9,5.15 1 1\nmod/y.go:2.14,3.4 1 1\n"), 0600))
	ev := evaluation{Function: "x.go:(*T).F"}
	coverage(dir, profile, &ev)
	if ev.Covered != 1 || ev.Blocks != 2 {
		t.Fatal(ev)
	}
}
