import React, { useState } from 'react'
import { Form, Input, Button, Select, message, Typography, Divider } from 'antd'
import { ACCOUNTS, DEMO_PASSWORD } from '../api.js'

export default function Login({ onLogin }) {
  const [loading, setLoading] = useState(false)

  const submit = ({ account, password }) => {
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
    <div style={{ minHeight: '100vh', background: '#F7F7F8', display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 24 }}>
      <div style={{ width: '100%', maxWidth: 400 }}>
        <div style={{ textAlign: 'center', marginBottom: 36 }}>
          <div style={{ fontSize: 30, fontWeight: 800, letterSpacing: '1px', color: '#18181B' }}>AuraDerm</div>
          <div style={{ fontSize: 11, color: '#A1A1AA', letterSpacing: '3px', marginTop: 8 }}>MEDICAL DATA PLATFORM</div>
        </div>
        <div style={{ background: '#fff', border: '1px solid #E4E4E7', borderRadius: 14, padding: '34px 32px', boxShadow: '0 2px 16px rgba(24,24,27,.05)' }}>
          <Typography.Title level={4} style={{ marginTop: 0, marginBottom: 4, color: '#18181B' }}>角色登录</Typography.Title>
          <Typography.Paragraph type="secondary" style={{ marginBottom: 26, fontSize: 13 }}>
            选择角色进入对应工作台
          </Typography.Paragraph>
          <Form onFinish={submit} size="large" initialValues={{ account: 'admin' }}>
            <Form.Item name="account" rules={[{ required: true, message: '请选择账号' }]}>
              <Select options={Object.entries(ACCOUNTS).map(([k, v]) => ({ value: k, label: `${v.name}（${k}）` }))} />
            </Form.Item>
            <Form.Item name="password" rules={[{ required: true, message: '请输入密码' }]}>
              <Input.Password placeholder="密码" />
            </Form.Item>
            <Button type="primary" htmlType="submit" block loading={loading}
              style={{ height: 44, fontWeight: 700, background: '#18181B', borderRadius: 10 }}>
              登录
            </Button>
          </Form>
          <Divider style={{ margin: '22px 0 14px', borderColor: '#F0F0F1' }} />
          <Typography.Paragraph type="secondary" style={{ textAlign: 'center', fontSize: 12, marginBottom: 0 }}>
            演示密码 <Typography.Text code style={{ color: '#18181B' }}>demo123</Typography.Text> · 界面演示，非生产安全机制
          </Typography.Paragraph>
        </div>
      </div>
    </div>
  )
}
