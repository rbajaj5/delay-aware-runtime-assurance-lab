package main

import (
	"fmt"
	"strings"
)

func serverTest(modern bool) string {
	imports := ""
	invoke := `cfg:=&ServerConfig{Name:name,DataDir:path,NewCluster:true,Cluster:newCluster("local-test")}
 srv,err:=NewServer(cfg)`
	if modern {
		imports = `;"go.etcd.io/etcd/server/v3/config";"go.uber.org/zap"`
		invoke = `cfg:=config.ServerConfig{Logger:zap.NewNop(),Name:name,DataDir:path,NewCluster:true,MaxRequestBytes:size}
 srv,err:=NewServer(cfg)`
	}
	var tests strings.Builder
	sizes := []int{1024}
	if modern {
		sizes = append(sizes, 16<<20)
	}
	for _, sz := range sizes {
		for _, name := range []string{"node-1", "local node"} {
			for _, blocked := range []bool{false, true} {
				fmt.Fprintf(&tests, "check(%q,%d,%t)\n", name, sz, blocked)
			}
		}
	}
	return `package etcdserver
 import("os";"testing";"path/filepath";"strings";"fmt"` + imports + `)
 func TestQueueTarget(t *testing.T){
 check:=func(name string,size uint,blocked bool){
  t.Run(fmt.Sprintf("node_%s_size_%d_file_%t",name,size,blocked),func(t *testing.T){
   path:=t.TempDir()
   if blocked{
     path=filepath.Join(path,"file")
     if err:=os.WriteFile(path,[]byte("sentinel"),0600); err!=nil{t.Fatal(err)}
   }
   ` + invoke + `
   if err==nil||srv!=nil{t.Fatal("accepted invalid bootstrap configuration")}
   if !blocked && !strings.Contains(err.Error(),name){t.Fatalf("unexpected error: %v",err)}
   if blocked{
     b,e:=os.ReadFile(path)
     if e!=nil || string(b)!="sentinel"{t.Fatal("overwrote regular file")}
   }
  })
 }
 ` + tests.String() + "}\n"
}

func compactTest() string {
	var tests strings.Builder
	for _, batch := range []int{1, 2, 4, 9} {
		for _, limit := range []int{1, 3, 6} {
			for _, step := range []int{0, 2, 3} {
				fmt.Fprintf(&tests, "check(%d,%d,%d)\n", batch, limit, step)
			}
		}
	}
	return `package mvcc
 import("testing";"fmt";"time";"go.uber.org/zap/zaptest";"go.etcd.io/etcd/server/v3/lease"
 betesting "go.etcd.io/etcd/server/v3/storage/backend/testing"
 "go.etcd.io/etcd/server/v3/storage/schema")
 func TestQueueTarget(t *testing.T){
 check:=func(batch int,limit,step int64){
  t.Run(fmt.Sprintf("batch_%d_cut_%d_keep_every_%d",batch,limit,step),func(t *testing.T){
   b,_:=betesting.NewDefaultTmpBackend(t)
   s:=NewStore(zaptest.NewLogger(t),b,&lease.FakeLessor{},StoreConfig{CompactionBatchLimit:batch,CompactionSleepInterval:time.Millisecond})
   defer cleanup(s,b)
   keep:=map[Revision]struct{}{}
   tx:=b.BatchTx()
   tx.Lock()
   for i:=int64(1);i<=6;i++{
     rev:=Revision{Main:i}
     tx.UnsafePut(schema.Key,RevToBytes(rev,NewRevBytes()),[]byte{byte(i)})
     if i<=limit && step>0 && i%step==0{keep[rev]=struct{}{}}
   }
   tx.Unlock()
   idx:=newFakeIndex()
   idx.indexCompactRespc<-keep
   s.kvindex=idx
   if _,err:=s.scheduleCompaction(limit,0);err!=nil{t.Fatal(err)}
   tx.Lock();defer tx.Unlock()
   for i:=int64(1);i<=6;i++{
     k,v:=tx.UnsafeRange(schema.Key,RevToBytes(Revision{Main:i},NewRevBytes()),nil,0)
     want:=i>limit || (step>0 && i%step==0)
     if (len(k)>0)!=want || (want && (len(v)!=1||string(v[0])!=string([]byte{byte(i)}))){t.Errorf("revision %d retained incorrectly",i)}
   }
   if done,_:=UnsafeReadFinishedCompact(tx);done!=limit{t.Error("wrong completion marker")}
  })
 }
 ` + tests.String() + "}\n"
}
