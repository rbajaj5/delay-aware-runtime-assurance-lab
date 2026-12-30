package main

import (
	"fmt"
	"strings"
)

func queryTest() string {
	var cases strings.Builder
	for low := -1; low <= 7; low++ {
		for high := low; high <= 7; high++ {
			for mask := 0; mask < 4; mask++ {
				fmt.Fprintf(&cases, "check(%d,%d,%d)\n", low, high, mask)
			}
		}
	}
	return `package tsdb
 import("testing";"fmt"
 "github.com/prometheus/prometheus/model/labels"
 "github.com/prometheus/prometheus/storage"
 "github.com/prometheus/prometheus/tsdb/chunks"
 "github.com/prometheus/prometheus/tsdb/index"
 "github.com/prometheus/prometheus/tsdb/tombstones")
 type queueIndex struct{IndexReader}
 func (queueIndex) Series(ref storage.SeriesRef,l *labels.Labels,m *[]chunks.Meta)error{
  if ref==1{return storage.ErrNotFound}
  *l=labels.FromStrings("source","queue")
  *m=[]chunks.Meta{{MinTime:0,MaxTime:2},{MinTime:4,MaxTime:6}}
  return nil
 }
 func TestQueueTarget(t *testing.T){
  check:=func(lo,hi int64,mask int){
   t.Run(fmt.Sprintf("from_%d_to_%d_delete_%d",lo,hi,mask),func(t *testing.T){
    stones:=tombstones.NewMemTombstones()
    if mask&1!=0 {stones.AddInterval(2,tombstones.Interval{Mint:0,Maxt:2})}
    if mask&2!=0 {stones.AddInterval(2,tombstones.Interval{Mint:4,Maxt:6})}
    b:=blockBaseSeriesSet{index:queueIndex{},p:index.NewListPostings([]storage.SeriesRef{1,2}),mint:lo,maxt:hi,tombstones:stones}
    want:=false
    for x:=lo;x<=hi;x++{if (x>=0 && x<=2 && mask&1==0)||(x>=4 && x<=6 && mask&2==0){want=true}}
    got:=b.Next()
    if b.Err()!=nil || got!=want {t.Fatalf("wrong series visibility: %t %v",got,b.Err())}
    if got && b.currIterFn()==nil{t.Fatal("missing iterator")}
    if b.Next()||b.Err()!=nil {t.Fatal("duplicate series or unexpected error")}
   })
  }
 ` + cases.String() + "}\n"
}

func restartTest() string {
	var cases strings.Builder
	for _, n := range []int{1, 3, 12} {
		for _, reuse := range []bool{false, true} {
			for _, limit := range []int{0, 2} {
				for _, zip := range []bool{false, true} {
					fmt.Fprintf(&cases, "check(%d,%t,%d,%t)\n", n, reuse, limit, zip)
				}
			}
		}
	}
	return `package scrape
 import("testing";"time";"fmt";"sync/atomic"
 "github.com/prometheus/common/model"
 "github.com/prometheus/prometheus/config"
 "github.com/prometheus/prometheus/model/labels")
 type queueOld struct{testLoop; cache *scrapeCache}
 func(l *queueOld)getCache()*scrapeCache{return l.cache}
 func TestQueueTarget(t *testing.T){
  check:=func(n int,reuse bool,limit uint,compressed bool){
   t.Run(fmt.Sprintf("targets_%d_reuse_%t_limit_%d_zip_%t",n,reuse,limit,compressed),func(t *testing.T){
    cfg:=&config.ScrapeConfig{ScrapeInterval:model.Duration(3*time.Second),ScrapeTimeout:model.Duration(time.Second),TargetLimit:limit,EnableCompression:compressed}
    sp:=&scrapePool{config:cfg,activeTargets:map[uint64]*Target{},loops:map[uint64]loop{},metrics:newTestScrapeMetrics(t)}
    ends:=map[*Target]*atomic.Bool{}
    caches:=map[*Target]*scrapeCache{}
    for i:=0;i<n;i++{
     label:=labels.FromStrings(model.AddressLabel,fmt.Sprintf("localhost:%d",4000+i))
     node:=&Target{labels:label,discoveredLabels:label}
     stopped:=new(atomic.Bool)
     old:=&queueOld{cache:newScrapeCache(sp.metrics)}
     old.stopFunc=func(){stopped.Store(true)}
     ends[node]=stopped;caches[node]=old.cache
     sp.loops[node.hash()]=old;sp.activeTargets[node.hash()]=node
    }
    done:=make(chan *Target,n)
    sp.newLoop=func(o scrapeLoopOptions)loop{
     if o.interval!=3*time.Second||o.timeout!=time.Second||o.enableCompression!=compressed||o.cache==nil||(o.cache==caches[o.target])!=reuse{t.Error("incorrect options")}
     l:=&testLoop{}
     l.startFunc=func(_, _ time.Duration,_ chan<-error){
      if !ends[o.target].Load(){t.Error("overlapping loops")}
      if (l.getForcedError()!=nil)!=(limit>0 && n>int(limit)){t.Error("limit not enforced")}
      done<-o.target
     }
     return l
    }
    sp.restartLoops(reuse)
    seen:=map[*Target]bool{}
    for i:=0;i<n;i++{
     select{
      case node:= <-done: if seen[node]{t.Fatal("duplicate start")};seen[node]=true
      case <-time.After(3*time.Second):t.Fatal("restart not observed")
     }
    }
   })
  }
 ` + cases.String() + "}\n"
}
