import React, { useState, useEffect, useRef } from 'react'
import { Card, Input, Button, Space, Empty, Typography } from 'antd'

const PRESETS = ['满意度怎么样？', '客户生命周期怎么看？', '最近的项目和转化情况？', '数据健康度怎么样？']

export default function Assistant() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const bottomRef = useRef(null)

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages])

  const ask = async (question) => {
    if (!question.trim() || busy) return
    setInput('')
    const history = [...messages, { role: 'user', content: question }]
    setMessages(history)
    setBusy(true)
    const idx = history.length
    setMessages([...history, { role: 'assistant', content: '', source: '', streaming: true }])

    try {
      const resp = await fetch('/api/v1/llm/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
      })
      const reader = resp.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      let source = ''
      const update = (fn, streaming, src) =>
        setMessages(prev => prev.map((m, i) => i === idx ? { ...m, content: fn(m.content), streaming, source: src || m.source } : m))

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop()
        for (const line of lines) {
          const t = line.trim()
          if (!t.startsWith('data:')) continue
          const payload = JSON.parse(t.slice(5).trim())
          if (payload.meta) source = payload.meta.source === 'llm' ? 'AI 生成' : '本地模式回答'
          else if (payload.chunk) update(c => c + payload.chunk, true, source)
        }
      }
      update(c => c, false, source)
    } catch (e) {
      update(c => c + `\n（连接失败：${e}）`, false, '')
    }
    setBusy(false)
  }

  return (
    <div style={{ display: 'flex', gap: 16, height: 'calc(100vh - 150px)' }}>
      <Card style={{ flex: 1, borderRadius: 12, border: '1px solid #E4E4E7', display: 'flex', flexDirection: 'column', boxShadow: '0 1px 3px rgba(24,24,27,.04)' }}
        styles={{ body: { flex: 1, display: 'flex', flexDirection: 'column', padding: 16, overflow: 'hidden' } }}>
        <div style={{ flex: 1, overflowY: 'auto', paddingRight: 6 }}>
          {messages.length === 0 ? (
            <Empty description={<span style={{ color: '#A1A1AA' }}>问点什么，比如「我们机构的转化率怎么样？」</span>}
              style={{ marginTop: '16vh' }} />
          ) : messages.map((m, i) => (
            <div key={i} style={{ display: 'flex', justifyContent: m.role === 'user' ? 'flex-end' : 'flex-start', marginBottom: 14 }}>
              <div style={{ maxWidth: '76%' }}>
                <div style={{
                  padding: '10px 16px', borderRadius: 12, whiteSpace: 'pre-wrap', fontSize: 14, lineHeight: 1.75,
                  background: m.role === 'user' ? '#18181B' : '#F0F0F1',
                  color: m.role === 'user' ? '#fff' : '#18181B',
                  borderTopRightRadius: m.role === 'user' ? 2 : 12,
                  borderTopLeftRadius: m.role === 'user' ? 12 : 2,
                }}>
                  {m.content}{m.streaming && <span style={{ animation: 'blink 1s infinite' }}>▍</span>}
                </div>
                {m.source && <div style={{ fontSize: 11, color: '#A1A1AA', marginTop: 5 }}>来源：{m.source} · 数据为平台计算结果（演示数据）</div>}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>
        <style>{`@keyframes blink { 50% { opacity: 0 } }`}</style>
        <div style={{ marginTop: 10 }}>
          <Space wrap style={{ marginBottom: 10 }}>
            {PRESETS.map(p => <Button key={p} size="small" onClick={() => ask(p)}>{p}</Button>)}
          </Space>
          <Input.Search size="large" placeholder="问点什么，比如：我们机构的转化率怎么样？"
            enterButton="发送" value={input} onChange={e => setInput(e.target.value)}
            onSearch={ask} loading={busy} />
        </div>
      </Card>
      <Card title={<span style={{ fontSize: 14, color: '#18181B' }}>使用说明</span>}
        style={{ width: 270, borderRadius: 12, border: '1px solid #E4E4E7', boxShadow: '0 1px 3px rgba(24,24,27,.04)' }}>
        <ul style={{ color: '#57534E', lineHeight: 2.1, paddingLeft: 18, fontSize: 13, margin: 0 }}>
          <li>回答基于平台真实计算结果，不会编造数字</li>
          <li>可问：客户、满意度、转化、项目、趋势、生命周期、数据质量</li>
          <li>网络不稳定时自动切换为本地模式回答</li>
          <li>所有输出不构成诊断或治疗建议</li>
        </ul>
      </Card>
    </div>
  )
}
