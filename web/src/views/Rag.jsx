import React, { useState, useEffect } from 'react'
import { Card, Input, Button, Space, Tag, Typography, Alert, Empty, message, Table } from 'antd'

const PRESETS = [
  '到诊率是怎么计算的？',
  '客户编号重复有什么影响？',
  '模型的适用边界是什么？',
  '主模型 3 seeds 的 Test AUC 是多少？',
  '数据运营如何做一次治理？',
]

const cardStyle = { borderRadius: 12, border: '1px solid #E4E4E7', boxShadow: '0 1px 3px rgba(24,24,27,.04)' }

export default function Rag() {
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [kb, setKb] = useState(null)

  useEffect(() => {
    fetch('/api/rag/knowledge').then(r => r.json()).then(setKb).catch(() => {})
  }, [])

  const ask = async (q) => {
    const question = q ?? input
    if (!question.trim() || busy) return
    setInput('')
    setBusy(true)
    try {
      const r = await fetch('/api/rag/ask', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, top_k: 4, use_llm: true }),
      }).then(res => res.json())
      setResult(r)
    } catch (e) { message.error('问答失败：' + e) }
    setBusy(false)
  }

  return (
    <div>
      <Alert type="info" showIcon style={{ borderRadius: 10, marginBottom: 14 }}
        message={`知识库问答：BM25 关键词 + TF-IDF 向量混合检索（RRF 融合 + 确定性重排）→ 引用来源回答。
          ${kb ? `当前知识库 ${kb.n_entries} 条：` + Object.entries(kb.by_type || {}).map(([k, v]) => `${k} ${v}`).join(' / ') : ''}
          回答必须附引用，无来源不编造；LLM 不可用时自动使用离线模板。`} />
      <Card title={<span style={{ fontSize: 14, color: '#18181B' }}>知识库问答</span>}
        style={cardStyle} styles={{ body: { paddingTop: 14 } }}>
        <Space wrap style={{ marginBottom: 12 }}>
          {PRESETS.map(p => <Button key={p} size="small" onClick={() => ask(p)}>{p}</Button>)}
        </Space>
        <Input.Search size="large" placeholder="问平台知识库，例如：数据字典里同意状态有哪些取值？"
          enterButton="提问" value={input} onChange={e => setInput(e.target.value)}
          onSearch={ask} loading={busy} />
      </Card>

      {result && (
        <Card title={<span style={{ fontSize: 14, color: '#18181B' }}>回答</span>}
          style={{ ...cardStyle, marginTop: 14 }} styles={{ body: { paddingTop: 14 } }}>
          <Space wrap style={{ marginBottom: 10 }}>
            <Tag color={result.fallback ? 'orange' : 'green'}>
              {result.fallback ? '离线模板' : 'LLM 生成'}
            </Tag>
            <Tag color="default">检索 {result.retrieval?.n_hits} 条 · {result.retrieval?.total_ms}ms</Tag>
          </Space>
          <div style={{ background: '#FAFAF9', border: '1px solid #ECECEE', borderRadius: 10,
            padding: '12px 16px', whiteSpace: 'pre-wrap', lineHeight: 1.8 }}>
            {result.answer}
          </div>
          <Typography.Text strong style={{ display: 'block', margin: '14px 0 8px' }}>引用来源</Typography.Text>
          <Table size="small" rowKey="id" pagination={false} dataSource={result.references || []}
            columns={[
              { title: '标题', dataIndex: 'title', width: 220 },
              { title: '来源', dataIndex: 'source', width: 180 },
              { title: '得分', dataIndex: 'score', width: 80 },
            ]} />
        </Card>
      )}
      {!result && <Empty description="输入问题开始检索" style={{ marginTop: 40 }} />}
    </div>
  )
}
