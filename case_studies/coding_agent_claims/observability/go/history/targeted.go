package main

import (
	"crypto/sha256"
	"fmt"
	"go/format"
	"regexp"
	"strconv"
	"strings"
)

func sourceID(b []byte) string { return fmt.Sprintf("%x", sha256.Sum256(b)) }

// New-side hunk ranges in ABC when a single proposal is omitted.
// Further intersect with the tested function's coverage spans in the report.
func (h history) addedLines(ids [7]string, file string) map[string][]int {
	out := map[string][]int{}
	re := regexp.MustCompile("(?m)^@@ -[0-9,]+ \\+([0-9]+)(?:,([0-9]+))? @@")
	for i, label := range []string{"C", "B", "A"} {
		diff := h.git("diff", "-U0", "--no-color", "--no-ext-diff", ids[3+i], ids[6], "--", file)
		out[label] = []int{}
		for _, m := range re.FindAllStringSubmatch(diff, -1) {
			first, err := strconv.Atoi(m[1])
			must(err)
			n := 1
			if m[2] != "" {
				n, err = strconv.Atoi(m[2])
				must(err)
			}
			for j := 0; j < n; j++ {
				out[label] = append(out[label], first+j)
			}
		}
	}
	return out
}

// Select reviewed, typed test adapters by path, receiver and function name.
// Generate once against the queued tree before testing any subset.
func (h history) generate(fn, tree string) []byte {
	file, method, ok := strings.Cut(fn, ":")
	if !ok {
		panic("bad target")
	}
	src, err := h.command("show", tree+":"+file)
	must(err)
	if _, ok := functionBodies(src)[method]; !ok {
		panic("target absent")
	}
	var body string
	switch fn {
	case "cmd/prometheus/main.go:(*flagConfig).setFeatureListOptions":
		body = flagsTest(string(src))
	default:
		body = otherTest(fn)
	}
	formatted, err := format.Source([]byte(body))
	must(err)
	return formatted
}

func flagsTest(src string) string {
	// Enumerate all triples from a fixed vocabulary. No outcomes or history IDs
	// are available to the oracle. Options not present in older branches may
	// be unknown there; compare their effect to isolated option behavior.
	keys := []string{"metadata-wal-records", "query-cost", "otlp-deltatocumulative", "otlp-native-delta-ingestion", "openmetrics2", "fast-startup", "type-and-unit-labels", "exemplar-storage"}
	var calls strings.Builder
	for _, key := range keys {
		if !strings.Contains(src, "case "+strconv.Quote(key)+":") {
			panic("missing option " + key)
		}
	}
	for _, a := range keys {
		for _, b := range keys {
			for _, c := range keys {
				if a == b || a == c || b == c {
					continue
				}
				fmt.Fprintf(&calls, "check(%q,%q,%q)\n", a, b, c)
			}
		}
	}
	return `package main
 import("testing"; "strings"; "log/slog"; "io"; "reflect"; "slices")
 func TestQueueTarget(t *testing.T){
   run:=func(features ...string)(flagConfig,error){
     x:=flagConfig{featureList:features}
     err:=x.setFeatureListOptions(slog.New(slog.NewTextHandler(io.Discard,nil)))
     return x,err
   }
   field:=func(v any, name string)bool{
      f:=reflect.ValueOf(v).FieldByName(name)
      return f.IsValid() && f.Bool()
   }
   single,_:=run("metadata-wal-records")
   query,_:=run("query-cost")
   check:=func(keys ...string){
     t.Run(strings.Join(keys,"_"),func(t *testing.T){
       has:=func(s string)bool{return slices.Contains(keys,s)}
       conflict:=has("otlp-deltatocumulative") && has("otlp-native-delta-ingestion")
       for _,set:=range [][]string{keys,{strings.Join(keys,",")}}{
         v,err:=run(set...)
         if (err!=nil)!=conflict { t.Fatalf("unexpected option validation: %v",err) }
         if conflict {continue}
         meta:=has("metadata-wal-records")
         if v.web.AppendMetadata!=meta || v.scrape.AppendMetadata!=meta || v.tsdb.EnableMetadataWALRecords!=meta ||
           field(v.agent,"EnableMetadataWALRecords")!=(meta&&field(single.agent,"EnableMetadataWALRecords")) ||
           field(v.web,"EnableQueryCost")!=(has("query-cost")&&field(query.web,"EnableQueryCost")) ||
           v.web.NativeOTLPDeltaIngestion!=has("otlp-native-delta-ingestion") || v.web.ConvertOTLPDelta!=has("otlp-deltatocumulative") ||
           v.scrape.EnableOpenMetrics2!=has("openmetrics2") || v.tsdb.EnableFastStartup!=has("fast-startup") ||
           v.web.EnableTypeAndUnitLabels!=has("type-and-unit-labels") || v.scrape.EnableTypeAndUnitLabels!=has("type-and-unit-labels") ||
           v.tsdb.EnableExemplarStorage!=has("exemplar-storage") {t.Fatal("combined flags changed independent settings")}
       }
     })
   }
 ` + calls.String() + "}\n"
}

func otherTest(fn string) string {
	switch fn {
	case "res.go:(*DefaultRes).SendFile":
		return fileTest()
	case "tsdb/querier.go:(*blockBaseSeriesSet).Next":
		return queryTest()
	case "scrape/scrape.go:(*scrapePool).restartLoops":
		return restartTest()
	case "reflect_map.go:(*sortKeysMapEncoder).Encode":
		return jsonTest()
	case "etcdmain/config.go:newConfig", "etcdmain/config.go:NewConfig":
		_, ctor, _ := strings.Cut(fn, ":")
		return fmt.Sprintf(`package etcdmain
import "testing"
func TestQueueTarget(t *testing.T){
 t.Run("distinct",func(t *testing.T){
   a,b:=%s(),%s()
   if a==nil||b==nil||a==b {t.Error("configuration instances must be independent")}
 })
}`, ctor, ctor)
	case "etcdserver/server.go:NewServer", "server/etcdserver/server.go:NewServer":
		return serverTest(strings.HasPrefix(fn, "server/"))
	case "server/storage/mvcc/kvstore_compaction.go:(*store).scheduleCompaction":
		return compactTest()
	default:
		panic("no contract for " + fn)
	}
}
