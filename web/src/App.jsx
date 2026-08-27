import React, { useState } from 'react'
import { ConfigProvider, Layout, Menu, Typography, Space, Dropdown, Avatar } from 'antd'
import { UserOutlined } from '@ant-design/icons'
import zhCN from 'antd/locale/zh_CN'
import { lazy, Suspense } from 'react'
const Login = lazy(() => import('./views/Login.jsx'))
const Dashboard = lazy(() => import('./views/Dashboard.jsx'))
const Health = lazy(() => import('./views/Health.jsx'))
const Assistant = lazy(() => import('./views/Assistant.jsx'))
const Ingest = lazy(() => import('./views/Ingest.jsx'))
const Clinic = lazy(() => import('./views/Clinic.jsx'))
const Agent = lazy(() => import('./views/Agent.jsx'))
const Rag = lazy(() => import('./views/Rag.jsx'))
import { ACCOUNTS } from './api.js'

const { Sider, Header, Content } = Layout

const MENU = {
  dashboard: { label: '经营驾驶舱', el: <Dashboard /> },
  health: { label: '数据体检中心', el: <Health /> },
  assistant: { label: 'AI 助手', el: <Assistant /> },
  ingest: { label: '数据接入', el: <Ingest /> },
  clinic: { label: '皮肤评估助手', el: <Clinic /> },
  agent: { label: '客户跟进 Agent', el: <Agent /> },
  rag: { label: '知识库问答', el: <Rag /> },
}

export default function App() {
  const [auth, setAuth] = useState(() => JSON.parse(sessionStorage.getItem('auraderm_auth') || 'null'))
  const [page, setPage] = useState('dashboard')

  if (!auth) return <Suspense fallback={null}><Login onLogin={setAuth} /></Suspense>

  const pages = ACCOUNTS[auth.account].pages
  const current = pages.includes(page) ? page : pages[0]
  const items = pages.map(k => ({ key: k, label: MENU[k].label }))

  return (
    <ConfigProvider locale={zhCN} theme={{
      token: {
        colorPrimary: '#B45309',
        colorText: '#18181B',
        colorTextSecondary: '#71717A',
        colorBorder: '#E4E4E7',
        colorBgLayout: '#F7F7F8',
        borderRadius: 10,
        fontFamily: '-apple-system, BlinkMacSystemFont, "PingFang SC", "HarmonyOS Sans SC", "Microsoft YaHei", sans-serif',
        fontSize: 14,
      },
      components: {
        Layout: { siderBg: '#FFFFFF', headerBg: '#FFFFFF', bodyBg: '#F7F7F8' },
        Menu: { itemBg: 'transparent', itemSelectedBg: '#F5F5F4', itemSelectedColor: '#18181B', itemColor: '#52525B', itemHoverBg: '#FAFAF9', activeBarBorderWidth: 0, itemBorderRadius: 8 },
        Card: { headerBg: 'transparent' },
        Button: { primaryShadow: 'none' },
      },
    }}>
      <Layout style={{ minHeight: '100vh' }}>
        <Sider width={224} style={{ borderRight: '1px solid #E4E4E7' }}>
          <div style={{ padding: '26px 24px 18px' }}>
            <div style={{ fontSize: 19, fontWeight: 800, letterSpacing: '.2px', color: '#18181B' }}>AuraDerm</div>
            <div style={{ fontSize: 11.5, color: '#A1A1AA', marginTop: 3, letterSpacing: '.4px' }}>MEDICAL DATA PLATFORM</div>
          </div>
          <Menu mode="inline" selectedKeys={[current]} items={items} onClick={e => setPage(e.key)}
            style={{ borderInlineEnd: 'none', padding: '0 10px' }} />
          <div style={{ position: 'absolute', bottom: 18, left: 24, right: 24, fontSize: 11, color: '#A1A1AA', lineHeight: 1.8 }}>
            数据保存在本机 · 无需联网<br />演示数据模式 · 不构成医疗建议
          </div>
        </Sider>
        <Layout>
          <Header style={{ background: '#fff', padding: '0 28px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid #E4E4E7', height: 60, lineHeight: '60px' }}>
            <Typography.Text strong style={{ fontSize: 15, color: '#18181B', letterSpacing: '.2px' }}>
              {MENU[current].label}
            </Typography.Text>
            <Space size="large">
              <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                预测结果需专业人员复核
              </Typography.Text>
              <Dropdown menu={{ items: [
                { key: 'role', label: `角色 · ${ACCOUNTS[auth.account].role}`, disabled: true },
                { key: 'logout', label: '退出登录', onClick: () => { sessionStorage.removeItem('auraderm_auth'); setAuth(null) } },
              ] }}>
                <Avatar size={30} style={{ background: '#18181B', cursor: 'pointer', fontSize: 13 }} icon={<UserOutlined />} />
              </Dropdown>
            </Space>
          </Header>
          <Content style={{ padding: 28, background: '#F7F7F8', maxWidth: 1500, width: '100%', margin: '0 auto' }}>
            <Suspense fallback={<div style={{ textAlign: 'center', padding: 80, color: '#A1A1AA' }}>加载中…</div>}>
              {MENU[current].el}
            </Suspense>
          </Content>
        </Layout>
      </Layout>
    </ConfigProvider>
  )
}
