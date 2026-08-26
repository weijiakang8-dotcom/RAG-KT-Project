import React, { useState } from 'react'
import { ConfigProvider, Layout, Menu, Button, Space, Typography, Avatar, Dropdown } from 'antd'
import {
  DashboardOutlined, ExperimentOutlined, MessageOutlined, InboxOutlined,
  SafetyCertificateOutlined, UserOutlined, LogoutOutlined, MedicineBoxOutlined,
} from '@ant-design/icons'
import zhCN from 'antd/locale/zh_CN'
import Login from './views/Login.jsx'
import Dashboard from './views/Dashboard.jsx'
import Health from './views/Health.jsx'
import Assistant from './views/Assistant.jsx'
import Ingest from './views/Ingest.jsx'
import Clinic from './views/Clinic.jsx'
import { ACCOUNTS } from './api.js'

const { Sider, Header, Content } = Layout

const MENU = {
  dashboard: { label: '经营驾驶舱', icon: <DashboardOutlined />, el: <Dashboard /> },
  health: { label: '数据体检中心', icon: <ExperimentOutlined />, el: <Health /> },
  assistant: { label: 'AI 助手', icon: <MessageOutlined />, el: <Assistant /> },
  ingest: { label: '数据接入', icon: <InboxOutlined />, el: <Ingest /> },
  clinic: { label: '皮肤评估助手', icon: <MedicineBoxOutlined />, el: <Clinic /> },
}

export default function App() {
  const [auth, setAuth] = useState(() => JSON.parse(sessionStorage.getItem('auraderm_auth') || 'null'))
  const [page, setPage] = useState('dashboard')

  if (!auth) return <Login onLogin={setAuth} />

  const pages = ACCOUNTS[auth.account].pages
  const current = pages.includes(page) ? page : pages[0]
  const items = pages.map(k => ({ key: k, icon: MENU[k].icon, label: MENU[k].label }))

  return (
    <ConfigProvider locale={zhCN} theme={{
      token: { colorPrimary: '#2563EB', borderRadius: 10, fontFamily: '-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif' },
      components: { Layout: { siderBg: '#0B1F3A', headerBg: '#ffffff' }, Menu: { darkItemBg: '#0B1F3A', darkItemSelectedBg: '#2563EB' } },
    }}>
      <Layout style={{ minHeight: '100vh' }}>
        <Sider width={220} theme="dark">
          <div style={{ padding: '22px 20px 10px', color: '#fff' }}>
            <div style={{ fontSize: 20, fontWeight: 800 }}>🩺 AuraDerm</div>
            <div style={{ fontSize: 12, color: '#8FA3C0', marginTop: 2 }}>医美机构数据平台</div>
          </div>
          <Menu theme="dark" mode="inline" selectedKeys={[current]} items={items} onClick={e => setPage(e.key)} />
          <div style={{ position: 'absolute', bottom: 16, left: 20, right: 20, fontSize: 11, color: '#5E7394', lineHeight: 1.6 }}>
            数据保存在本机 · 无需联网<br />演示数据模式（synthetic）
          </div>
        </Sider>
        <Layout>
          <Header style={{ background: '#fff', padding: '0 24px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid #EDF0F5' }}>
            <Typography.Text strong style={{ fontSize: 16, color: '#16283E' }}>
              {MENU[current].label}
            </Typography.Text>
            <Space size="middle">
              <SafetyCertificateOutlined style={{ color: '#10B981' }} />
              <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                预测结果不构成诊断或治疗建议，需专业人员复核
              </Typography.Text>
              <Dropdown menu={{ items: [
                { key: 'role', label: `角色：${ACCOUNTS[auth.account].role}`, disabled: true },
                { key: 'logout', icon: <LogoutOutlined />, label: '退出登录', onClick: () => { sessionStorage.removeItem('auraderm_auth'); setAuth(null) } },
              ] }}>
                <Avatar style={{ background: '#2563EB', cursor: 'pointer' }} icon={<UserOutlined />} />
              </Dropdown>
            </Space>
          </Header>
          <Content style={{ padding: 24, background: '#F4F7FB' }}>
            {MENU[current].el}
          </Content>
        </Layout>
      </Layout>
    </ConfigProvider>
  )
}
