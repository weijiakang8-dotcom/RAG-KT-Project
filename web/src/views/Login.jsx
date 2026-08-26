import React, { useState } from 'react'
import { Card, Form, Input, Button, Select, message, Typography } from 'antd'
import { LockOutlined, UserOutlined } from '@ant-design/icons'
import { ACCOUNTS, DEMO_PASSWORD } from '../api.js'

export default function Login({ onLogin }) {
  const [loading, setLoading] = useState(false)
  const [account, setAccount] = useState('admin')

  const submit = ({ password }) => {
    setLoading(true)
    setTimeout(() => {
      if (password === DEMO_PASSWORD) {
        const auth = { account, ...ACCOUNTS[account] }
        sessionStorage.setItem('auraderm_auth', JSON.stringify(auth))
        onLogin(auth)
      } else {
        message.error('密码错误，请重试')
      }
      setLoading(false)
    }, 350)
  }

  return (
    <div style={{ minHeight: '100vh', display: 'flex', background: 'linear-gradient(120deg, #0B1F3A 0%, #1D4ED8 55%, #2563EB 100%)' }}>
      {/* 左侧品牌区 */}
      <div style={{ flex: 1.2, color: '#fff', padding: '8vh 6vw', display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
        <div style={{ fontSize: 44, fontWeight: 800, letterSpacing: 1 }}>🩺 AuraDerm</div>
        <div style={{ fontSize: 16, opacity: .85, marginTop: 10 }}>医美机构数据治理与分析平台</div>
        <div style={{ marginTop: 40, display: 'flex', gap: 14, flexWrap: 'wrap' }}>
          {[
            ['📊', '数据治理闭环', '体检式发现问题、一键修复'],
            ['🧬', '经营分析', '到诊、转化、复诊一目了然'],
            ['🤖', 'AI 助手', '大白话问数据，流式回答'],
          ].map(([icon, t, d]) => (
            <div key={t} style={{ background: 'rgba(255,255,255,.08)', border: '1px solid rgba(255,255,255,.18)', borderRadius: 16, padding: '18px 22px', width: 210, backdropFilter: 'blur(6px)' }}>
              <div style={{ fontSize: 26 }}>{icon}</div>
              <div style={{ fontWeight: 700, marginTop: 8 }}>{t}</div>
              <div style={{ fontSize: 12, opacity: .75, marginTop: 4 }}>{d}</div>
            </div>
          ))}
        </div>
        <div style={{ fontSize: 12, opacity: .6, marginTop: 40 }}>演示环境：角色密码统一 demo123 · 数据均为演示数据</div>
      </div>
      {/* 右侧登录卡片 */}
      <div style={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 24 }}>
        <Card style={{ width: 380, borderRadius: 18, boxShadow: '0 20px 60px rgba(11,31,58,.35)' }} styles={{ body: { padding: 36 } }}>
          <Typography.Title level={3} style={{ textAlign: 'center', marginBottom: 4 }}>角色登录</Typography.Title>
          <Typography.Paragraph type="secondary" style={{ textAlign: 'center', marginBottom: 24 }}>
            选择你的角色，进入专属工作台
          </Typography.Paragraph>
          <Form onFinish={submit} initialValues={{ password: '' }} size="large">
            <Form.Item name="account" initialValue="admin">
              <Select value={account} onChange={setAccount} prefix={<UserOutlined />}
                options={Object.entries(ACCOUNTS).map(([k, v]) => ({ value: k, label: `${v.name}（${k}）` }))} />
            </Form.Item>
            <Form.Item name="password" rules={[{ required: true, message: '请输入密码' }]}>
              <Input.Password prefix={<LockOutlined />} placeholder="密码" />
            </Form.Item>
            <Button type="primary" htmlType="submit" block loading={loading} style={{ height: 44, borderRadius: 10, fontWeight: 700 }}>
              登 录
            </Button>
          </Form>
          <Typography.Paragraph type="secondary" style={{ textAlign: 'center', fontSize: 12, marginTop: 18, marginBottom: 0 }}>
            演示密码：<Typography.Text code>demo123</Typography.Text>（界面演示，非生产安全机制）
          </Typography.Paragraph>
        </Card>
      </div>
    </div>
  )
}
