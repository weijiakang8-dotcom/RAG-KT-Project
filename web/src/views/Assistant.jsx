import React, { useState, useEffect, useRef } from 'react'
import { Card, Input, Button, Space, Tag, Alert, Empty, Typography } from 'antd'
import { SendOutlined, RobotOutlined } from '@ant-design/icons'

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
      const update = (content, streaming, src) =>
        setMessages(prev => prev.map((m, i) => i === idx ? { ...m, content, streaming, source: src || m.source } : m))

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
          if (payload.meta) { source = payload.meta.source === 'llm' ? 'AI 生成' : '本地模式回答' }
          else if (payload.chunk) update(m => m + payload.chunk, true, source)
          else if (payload.done) { /* done */ }
        }
      }
      update(m => m, false, source)
    } catch (e) {
      update(m => m + `\n（连接失败：${e}）`, false, '')
    }
    setBusy(false)
  }

  return (
    <div style={{ display: 'flex', gap: 16, height: 'calc(100vh - 140px)' }}>
      <Card style={{ flex: 1, borderRadius: 14, display: 'flex', flexDirection: 'column', boxShadow: '0 2px 10px rgba(22,40,62,.06)' }}
        styles={{ body: { flex: 1, display: 'flex', flexDirection: 'column', padding: 16, overflow: 'hidden' } }}>
        <div style={{ flex: 1, overflowY: 'auto', paddingRight: 6 }}>
          {messages.length === 0 ? (
            <Empty description={<span style={{ color: '#8A98AC' }}>问点什么，比如「我们机构的转化率怎么样？」</span>}
              style={{ marginTop: '18vh' }} />
          ) : messages.map((m, i) => (
            <div key={i} style={{ display: 'flex', justifyContent: m.role === 'user' ? 'flex-end' : 'flex-start', marginBottom: 14 }}>
              <div style={{ maxWidth: '76%' }}>
                {m.role === 'assistant' && <RobotOutlined style={{ color: '#2563EB', marginRight: 6 }} />}
                <div style={{
                  padding: '10px 14px', borderRadius: 12, whiteSpace: 'pre-wrap', fontSize: 14, lineHeight: 1.7,
                  background: m.role === 'user' ? '#2563EB' : '#F0F4FB',
                  color: m.role === 'user' ? '#fff' : '#16283E',
                  borderTopRightRadius: m.role === 'user' ? 2 : 12,
                  borderTopLeftRadius: m.role === 'user' ? 12 : 2,
                }}>
                  {m.content}{m.streaming && <span style={{ animation: 'blink 1s infinite' }}>▍</span>}
                </div>
                {m.source && <div style={{ fontSize: 11, color: '#9AA7BA', marginTop: 4 }}>来源：{m.source} · 数据：平台计算结果（演示数据）</div>}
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
            enterButton={<SendOutlined />} value={input} onChange={e => setInput(e.target.value)}
            onSearch={ask} loading={busy} />
        </div>
      </Card>
      <Card title="使用说明" style={{ width: 280, borderRadius: 14, boxShadow: '0 2px 10px rgba(22,40,62,.06)' }}>
        <ul style={{ color: '#5B6B84', lineHeight: 2, paddingLeft: 18, fontSize: 13 }}>
          <li>回答基于平台真实计算结果，不会编造数字</li>
          <li>可以问：客户、满意度、转化、项目、趋势、生命周期、数据质量</li>
          <li>网络不稳定时自动切换为本地模式回答</li>
          <li>所有输出不构成诊断或治疗建议</li>
        </ul>
      </Card>
    </div>
  )
}
