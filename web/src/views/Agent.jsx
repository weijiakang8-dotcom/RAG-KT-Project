import React, { useState, useEffect } from 'react'
import { Card, Input, Button, Space, Steps, Tag, Typography, Alert, Table, Empty, message } from 'antd'

const PRESETS = [
  '帮我看看客户 C00001 的到诊情况和复诊满意度，并给出跟进建议',
  '查询客户 C00002 的画像、项目偏好和数据质量情况',
  '客户 C00003 爽约率怎么样？给出跟进策略',
]

const cardStyle = { borderRadius: 12, border: '1px solid #E4E4E7', boxShadow: '0 1px 3px rgba(24,24,27,.04)' }

export default function Agent() {
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [traces, setTraces] = useState([])
  const [toolsList, setToolsList] = useState([])

  const load = () => {
    fetch('/api/agent/traces').then(r => r.json()).then(setTraces).catch(() => {})
    fetch('/api/agent/tools').then(r => r.json()).then(setToolsList).catch(() => {})
  }
  useEffect(load, [])

  const run = async (q) => {
    const question = q ?? input
    if (!question.trim() || busy) return
    setInput('')
    setBusy(true)
    try {
      const r = await fetch('/api/agent/followup', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ input: question, session_id: 'demo' }),
      }).then(res => res.json())
      setResult(r)
      load()
    } catch (e) { message.error('Agent 执行失败：' + e) }
    setBusy(false)
  }

  const planSteps = (result?.plan || []).map((p, i) => ({ title: p.tool, description: JSON.stringify(p.args) }))

  return (
    <div>
      <Alert type="warning" showIcon style={{ borderRadius: 10, marginBottom: 14 }}
        message="本页面仅使用合成 Aura Clinic 数据（synthetic=true）；输出为内部运营演示，不构成医疗建议，执行前需人工审核。" />
      <Row2 />
      <Card title={<span style={{ fontSize: 14, color: '#18181B' }}>客户跟进 Agent</span>}
        style={cardStyle} styles={{ body: { paddingTop: 14 } }}>
        <Typography.Paragraph type="secondary" style={{ fontSize: 13 }}>
          流程：规划（LangGraph）→ 白名单工具调用（只读）→ 反思 → 跟进建议 → 人工审核。
          {toolsList.length > 0 && ` 可用工具 ${toolsList.length} 个：${toolsList.map(t => t.name).join(' / ')}`}
        </Typography.Paragraph>
        <Space wrap style={{ marginBottom: 12 }}>
          {PRESETS.map(p => <Button key={p} size="small" onClick={() => run(p)}>{p.slice(0, 22)}…</Button>)}
        </Space>
        <Input.Search size="large" placeholder="输入跟进需求，例如：查看客户 C00001 的画像和满意度，给出建议"
          enterButton="执行" value={input} onChange={e => setInput(e.target.value)}
          onSearch={run} loading={busy} />
      </Card>

      {result && (
        <Card title={<span style={{ fontSize: 14, color: '#18181B' }}>执行结果</span>}
          style={{ ...cardStyle, marginTop: 14 }} styles={{ body: { paddingTop: 14 } }}>
          <Space wrap style={{ marginBottom: 10 }}>
            <Tag color="default">trace: {result.trace_id}</Tag>
            <Tag color={result.fallback_status === 'llm' ? 'green' : 'orange'}>
              {result.provider} · {result.model}
            </Tag>
            {result.fallback_status === 'template' && <Tag color="orange">离线模板模式</Tag>}
          </Space>
          <Steps size="small" items={planSteps} style={{ marginBottom: 12 }} />
          <Typography.Text strong>工具调用</Typography.Text>
          <Table size="small" style={{ marginTop: 6, marginBottom: 12 }} rowKey={(r, i) => i}
            pagination={false} dataSource={result.tool_calls || []}
            columns={[
              { title: '工具', dataIndex: 'tool', width: 180 },
              { title: '参数', dataIndex: 'args', render: a => <code>{JSON.stringify(a)}</code> },
              { title: '状态', dataIndex: 'ok', width: 80, render: ok => ok ? <Tag color="green">成功</Tag> : <Tag color="red">失败</Tag> },
            ]} />
          <Typography.Paragraph type="secondary" style={{ fontSize: 13 }}>
            <b>反思：</b>{result.reflection}
          </Typography.Paragraph>
          <div style={{ background: '#FAFAF9', border: '1px solid #ECECEE', borderRadius: 10, padding: '12px 16px', whiteSpace: 'pre-wrap', lineHeight: 1.8 }}>
            {result.final_output}
          </div>
        </Card>
      )}

      <Card title={<span style={{ fontSize: 14, color: '#18181B' }}>执行记录（trace）</span>}
        style={{ ...cardStyle, marginTop: 14 }} styles={{ body: { paddingTop: 14 } }}>
        {traces.length === 0 ? <Empty description="暂无执行记录" />
          : <Table size="small" rowKey="trace_id" dataSource={[...traces].reverse()} pagination={false}
              columns={[
                { title: 'trace_id', dataIndex: 'trace_id', width: 180 },
                { title: '输入', dataIndex: 'input', ellipsis: true },
                { title: '工具', dataIndex: 'tool_calls', width: 160, render: c => (c || []).map(x => x.tool).join(' / ') },
                { title: '模式', dataIndex: 'fallback_status', width: 90, render: v => <Tag color={v === 'llm' ? 'green' : 'orange'}>{v}</Tag> },
                { title: '时间', dataIndex: 'created_at', width: 160 },
              ]} />}
      </Card>
    </div>
  )
}

function Row2() { return null }
