import React, { useEffect, useState } from 'react'
import { Row, Col, Card, Statistic, Spin, Empty, Alert } from 'antd'
import * as echarts from 'echarts'
import { getOverview, getMonthly, getLifecycle, getAppointments } from '../api.js'

const BRAND = ['#2563EB', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6', '#06B6D4']

function useChart(ref, option) {
  useEffect(() => {
    if (!ref.current || !option) return
    const chart = echarts.init(ref.current)
    chart.setOption(option)
    const onResize = () => chart.resize()
    window.addEventListener('resize', onResize)
    return () => { window.removeEventListener('resize', onResize); chart.dispose() }
  }, [ref, option])
}

export default function Dashboard() {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const monthlyRef = React.useRef()
  const funnelRef = React.useRef()
  const pieRef = React.useRef()

  useEffect(() => {
    Promise.all([getOverview(), getMonthly(), getLifecycle(), getAppointments()])
      .then(([ov, mt, lc, ap]) => setData({ ov, mt, lc, ap }))
      .catch(e => setError(String(e)))
  }, [])

  const km = data?.ov?.key_metrics || {}
  const monthly = (data?.mt?.monthly || []).map(r => ({ ym: r.ym, revenue: Number(r.revenue) || 0 }))
  const funnel = data?.lc?.funnel || []
  const status = (data?.ap?.status_distribution || []).map(r => ({ name: { scheduled: '已预约', arrived: '已到诊', noshow: '爽约', cancelled: '已取消' }[r.status] || r.status, value: r.c }))

  useChart(monthlyRef, monthly.length ? {
    grid: { left: 56, right: 20, top: 40, bottom: 30 },
    tooltip: { trigger: 'axis' },
    title: { text: '月度营收趋势', left: 12, textStyle: { fontSize: 14, color: '#16283E' } },
    xAxis: { type: 'category', data: monthly.map(r => r.ym) },
    yAxis: { type: 'value', name: '元' },
    series: [{ type: 'line', smooth: true, data: monthly.map(r => r.revenue), areaStyle: { opacity: .15 },
      lineStyle: { color: '#2563EB', width: 3 }, itemStyle: { color: '#2563EB' }, symbolSize: 7 }],
  } : null)

  useChart(funnelRef, funnel.length ? {
    tooltip: { trigger: 'item' },
    title: { text: '客户生命周期（每 100 位客户）', left: 12, textStyle: { fontSize: 14, color: '#16283E' } },
    series: [{ type: 'funnel', left: '12%', top: 44, bottom: 10, width: '76%', minSize: '22%',
      label: { formatter: p => `${p.name}  ${p.value}%` },
      data: funnel.map((s, i) => ({ name: s.stage, value: Number(s.rate) })) }],
  } : null)

  useChart(pieRef, status.length ? {
    tooltip: { trigger: 'item' },
    title: { text: '预约状态分布', left: 12, textStyle: { fontSize: 14, color: '#16283E' } },
    legend: { bottom: 6 },
    color: BRAND,
    series: [{ type: 'pie', radius: ['42%', '68%'], center: ['50%', '52%'],
      itemStyle: { borderRadius: 8, borderColor: '#fff', borderWidth: 2 },
      label: { formatter: '{b}: {c}' },
      data: status }],
  } : null)

  if (error) return <Alert type="error" showIcon message="数据加载失败" description={error} />
  if (!data) return <div style={{ textAlign: 'center', padding: 80 }}><Spin size="large" /></div>

  const kpis = [
    { title: '业务记录总数', value: data.ov.total_records, suffix: '', color: '#2563EB' },
    { title: '到诊率', value: km.appointment_arrival_rate ?? '-', suffix: '%', color: '#10B981' },
    { title: '爽约率', value: km.no_show_rate ?? '-', suffix: '%', color: '#F59E0B' },
    { title: '成交转化率', value: km.conversion_rate ?? '-', suffix: '%', color: '#8B5CF6' },
    { title: '平均满意度', value: km.avg_satisfaction ?? '-', suffix: '/5', color: '#06B6D4' },
    { title: '待处理数据问题', value: data.ov.open_issues?.open ?? '-', suffix: '', color: '#EF4444' },
  ]

  return (
    <div>
      <Row gutter={[16, 16]}>
        {kpis.map(k => (
          <Col span={4} key={k.title}>
            <Card styles={{ body: { padding: 18 } }}
              style={{ borderRadius: 14, borderTop: `4px solid ${k.color}`, boxShadow: '0 2px 10px rgba(22,40,62,.06)' }}>
              <Statistic title={<span style={{ fontSize: 13, color: '#5B6B84' }}>{k.title}</span>}
                value={k.value} suffix={k.suffix}
                valueStyle={{ color: '#16283E', fontWeight: 800 }} />
            </Card>
          </Col>
        ))}
      </Row>
      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col span={12}><Card style={{ borderRadius: 14, boxShadow: '0 2px 10px rgba(22,40,62,.06)' }}><div ref={monthlyRef} style={{ height: 300 }} /></Card></Col>
        <Col span={12}><Card style={{ borderRadius: 14, boxShadow: '0 2px 10px rgba(22,40,62,.06)' }}><div ref={funnelRef} style={{ height: 300 }} /></Card></Col>
        <Col span={12}><Card style={{ borderRadius: 14, boxShadow: '0 2px 10px rgba(22,40,62,.06)' }}><div ref={pieRef} style={{ height: 300 }} /></Card></Col>
        <Col span={12}>
          <Card title="经营要点" style={{ borderRadius: 14, boxShadow: '0 2px 10px rgba(22,40,62,.06)' }}>
            <ul style={{ lineHeight: 2.2, color: '#2C3E58', paddingLeft: 20 }}>
              <li>到诊率 {km.appointment_arrival_rate ?? '-'}%：反映预约质量与提醒机制</li>
              <li>爽约率 {km.no_show_rate ?? '-'}%：高的渠道/时段应加强提醒</li>
              <li>转化率 {km.conversion_rate ?? '-'}%：结合来源渠道评估投放效果</li>
              <li>满意度 {km.avg_satisfaction ?? '-'}/5：低于 4 分需关注服务环节</li>
              <li>数据问题 {data.ov.open_issues?.open ?? 0} 项：建议尽快安排数据体检</li>
            </ul>
          </Card>
        </Col>
      </Row>
    </div>
  )
}
