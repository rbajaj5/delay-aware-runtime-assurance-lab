package main

import (
	"bytes"
	"go/format"
	"os"
	"path/filepath"
	"testing"
)

func TestContractRegeneration(t *testing.T) {
	for _, pair := range []struct{ file, body string }{
		{"fiber-1", fileTest()}, {"fiber-2", fileTest()}, {"go-1", jsonTest()},
		{"etcd-3", serverTest(false)}, {"etcd-4", serverTest(true)}, {"etcd-5", compactTest()},
		{"prometheus-8", restartTest()}, {"prometheus-9", queryTest()},
	} {
		got, err := format.Source([]byte(pair.body))
		if err != nil {
			t.Fatal(err)
		}
		saved, err := os.ReadFile(filepath.Join("..", "..", "targeted", pair.file+".go.txt"))
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, bytes.ReplaceAll(saved, []byte("\r\n"), []byte("\n"))) {
			t.Error(pair.file)
		}
	}
}
