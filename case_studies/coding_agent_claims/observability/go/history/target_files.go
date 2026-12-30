package main

import (
	"fmt"
	"strings"
)

func fileTest() string {
	var calls strings.Builder
	for _, name := range []string{"queue.txt", "box 1.txt", "100%25.txt", "100%.txt", "hash#.txt", "sub/item.txt"} {
		for _, enc := range []string{"identity", "gzip"} {
			for _, attach := range []bool{false, true} {
				for _, part := range []bool{false, true} {
					for _, tag := range []bool{false, true} {
						fmt.Fprintf(&calls, "check(%q,%q,%t,%t,%t)\n", name, enc, attach, part, tag)
					}
				}
			}
		}
	}
	return `package fiber
 import("testing";"fmt";"bytes";"compress/gzip";"io";"strings";"testing/fstest";"github.com/valyala/fasthttp")
 func TestQueueTarget(t *testing.T){
  app:=New()
  files:=fstest.MapFS{}
  check:=func(name,enc string,download,part,tag bool){
    t.Run(fmt.Sprintf("%s_%s_download%t_range%t_tag%t",strings.ReplaceAll(name,"/","-"),enc,download,part,tag),func(t *testing.T){
     data:=bytes.Repeat([]byte(name+" only\n"),512)
     files[name]=&fstest.MapFile{Data:data}
     c:=app.AcquireCtx(&fasthttp.RequestCtx{})
     defer app.ReleaseCtx(c)
     c.Request().Header.SetMethod("GET")
     c.Request().Header.Set(HeaderAcceptEncoding,enc)
     if tag{c.Set(HeaderETag,"\"queue\"")}
     if part { c.Request().Header.Set(HeaderRange,"bytes=0-17") }
     err:=c.SendFile(name,SendFile{FS:files,Download:download,Compress:true,ByteRange:true})
     if err!=nil{t.Fatal(err)}
     r:=c.Response()
     got:=r.Body()
     encoding:=string(r.Header.Peek(HeaderContentEncoding))
     if encoding=="gzip"{
       if enc!="gzip"{t.Fatal("unexpected gzip")}
       z,e:=gzip.NewReader(bytes.NewReader(got));if e!=nil{t.Fatal(e)}
       got,e=io.ReadAll(z);z.Close();if e!=nil{t.Fatal(e)}
     }
     wantStatus:=200
     if part{wantStatus=206;data=data[:18]}
     if r.StatusCode()!=wantStatus||!bytes.Equal(got,data){t.Errorf("status %d; got %d bytes; want %d",r.StatusCode(),len(got),len(data))}
     if strings.HasPrefix(string(r.Header.Peek(HeaderContentDisposition)),"attachment")!=download{t.Error("incorrect download disposition")}
     if !strings.Contains(strings.ToLower(string(r.Header.Peek(HeaderVary))),"accept-encoding"){t.Error("missing representation selector")}
     if tag && enc=="gzip" && !part {
       ref:=app.AcquireCtx(&fasthttp.RequestCtx{})
       defer app.ReleaseCtx(ref)
       ref.Request().Header.SetMethod("GET")
       ref.Request().Header.Set(HeaderAcceptEncoding,"identity")
       ref.Set(HeaderETag,"\"queue\"")
       if err:=ref.SendFile(name,SendFile{FS:files,Download:download,Compress:true,ByteRange:true});err!=nil{t.Fatal(err)}
       plain:=ref.Response()
       if encoding!="gzip" || len(plain.Header.Peek(HeaderContentEncoding))!=0 || !bytes.Equal(plain.Body(),data) || bytes.Equal(plain.Body(),r.Body()){
          t.Fatal("expected two different encodings")
       }
       a,b:=string(plain.Header.Peek(HeaderETag)),string(r.Header.Peek(HeaderETag))
       t.Logf("queue-tags %s %s %d %d",a,b,len(plain.Body()),len(r.Body()))
       if a!="" && !strings.HasPrefix(a,"W/") && a==b {t.Error("strong validator reused for compressed bytes")}
     }
    })
  }
 ` + calls.String() + "}\n"
}

func jsonTest() string {
	return `package test
 import("encoding/json";"testing";"fmt";"bytes";jsoniter "github.com/json-iterator/go")
 func TestQueueTarget(t *testing.T){
  for i,obj:=range []map[string]int{nil,{},{"z":1},{"z":1,"a":2},{"line\nbreak":1,"z":3}}{
   t.Run(fmt.Sprintf("map_%d",i),func(t *testing.T){
    want,err:=json.MarshalIndent(obj,"","  ");if err!=nil{t.Fatal(err)}
    got,err:=jsoniter.ConfigCompatibleWithStandardLibrary.MarshalIndent(obj,"","  ")
    if err!=nil || !bytes.Equal(want,got){t.Errorf("map output %q vs %q: %v",got,want,err)}
   })
  }
 }`
}
