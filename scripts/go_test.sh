#!/usr/bin/env bash
set -e
WS=${HELM_WS:-/mnt/data_disk_2/lipeishuo}
cd "$(dirname "$0")/.." 
export PATH=$WS/tools/go/bin:$PATH
export GOPATH=${GOPATH:-$WS/gopath}
export GOPROXY=${GOPROXY:-https://goproxy.cn,direct}
export GOCACHE=${GOCACHE:-$WS/gocache}
export TMPDIR=${TMPDIR:-$WS/tmp}
cd gateway
go vet ./...
go test ./... -count=1
