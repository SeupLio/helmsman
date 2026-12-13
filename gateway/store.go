package main

import (
	"database/sql"
	"log"
	"time"

	_ "github.com/jackc/pgx/v5/stdlib"
)

// PostgresLogger 把请求日志批量写入 Postgres（异步，不阻塞请求路径）。
type PostgresLogger struct {
	db *sql.DB
	ch chan Entry
}

func NewPostgresLogger(dsn string) (*PostgresLogger, error) {
	db, err := sql.Open("pgx", dsn)
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(4)
	if err := db.Ping(); err != nil {
		return nil, err
	}
	_, err = db.Exec(`CREATE TABLE IF NOT EXISTS gateway_requests (
		request_id TEXT PRIMARY KEY,
		key_id TEXT NOT NULL,
		model TEXT NOT NULL,
		prompt_tokens INT NOT NULL DEFAULT 0,
		completion_tokens INT NOT NULL DEFAULT 0,
		cached_tokens INT NOT NULL DEFAULT 0,
		cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
		latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
		status INT NOT NULL,
		upstream TEXT,
		error TEXT,
		created_at TIMESTAMPTZ NOT NULL DEFAULT now()
	)`)
	if err != nil {
		return nil, err
	}
	l := &PostgresLogger{db: db, ch: make(chan Entry, 1024)}
	go l.loop()
	return l, nil
}

func (l *PostgresLogger) loop() {
	batch := make([]Entry, 0, 64)
	flush := func() {
		if len(batch) == 0 {
			return
		}
		tx, err := l.db.Begin()
		if err != nil {
			log.Printf("gateway log tx: %v", err)
			batch = batch[:0]
			return
		}
		stmt, err := tx.Prepare(`INSERT INTO gateway_requests(request_id,key_id,model,prompt_tokens,
			completion_tokens,cached_tokens,cost_usd,latency_ms,status,upstream,error,created_at)
			VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12) ON CONFLICT (request_id) DO NOTHING`)
		if err == nil {
			for _, e := range batch {
				_, _ = stmt.Exec(e.RequestID, e.KeyID, e.Model, e.PromptTok, e.ComplTok, e.CachedTok,
					e.CostUSD, e.LatencyMS, e.Status, e.Upstream, e.Error, e.CreatedAt)
			}
			_ = stmt.Close()
		}
		_ = tx.Commit()
		batch = batch[:0]
	}
	ticker := time.NewTicker(200 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case e, ok := <-l.ch:
			if !ok {
				flush()
				return
			}
			batch = append(batch, e)
			if len(batch) >= 64 {
				flush()
			}
		case <-ticker.C:
			flush()
		}
	}
}

func (l *PostgresLogger) Log(e Entry) {
	select {
	case l.ch <- e:
	default:
		// 队列满时丢弃日志而不是阻塞请求；指标里仍能看到请求数
	}
}

func (l *PostgresLogger) Close() {
	close(l.ch)
	time.Sleep(50 * time.Millisecond)
	_ = l.db.Close()
}
