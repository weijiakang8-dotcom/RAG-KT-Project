import React, { useEffect, useState } from 'react'
import { Row, Col, Card, Statistic, Spin, Alert } from 'antd'
import * as echarts from 'echarts/core'
import { LineChart, PieChart, FunnelChart } from 'echarts/charts'
import { TitleComponent, TooltipComponent, GridComponent, LegendComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
echarts.use([LineChart, PieChart, FunnelChart, TitleComponent, TooltipComponent, GridComponent, LegendComponent, CanvasRenderer])
import { getOverview, getMonthly, getLifecycle, getAppointments } from '../api.js'

const INK = ['#18181B', '#B45309', '#57534E', '#78716C', '#A8A29E', '#44403C']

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

const cardStyle = { borderRadius: 12, border: '1px solid #E4E4E7', boxShadow: '0 1px 3px rgba(24,24,27,.04)' }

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
    grid: { left: 64, right: 24, top: 44, bottom: 32 },
    tooltip: { trigger: 'axis' },
    title: { text: '月度营收趋势', left: 4, top: 6, textStyle: { fontSize: 14, fontWeight: 700, color: '#18181B' } },
    xAxis: { type: 'category', data: monthly.map(r => r.ym), axisLine: { lineStyle: { color: '#E4E4E7' } }, axisLabel: { color: '#71717A' } },
    yAxis: { type: 'value', name: '元', nameTextStyle: { color: '#A1A1AA' }, splitLine: { lineStyle: { color: '#F0F0F1' } }, axisLabel: { color: '#71717A' } },
    series: [{ type: 'line', smooth: true, data: monthly.map(r => r.revenue),
      lineStyle: { color: '#B45309', width: 2.5 }, itemStyle: { color: '#B45309' }, symbolSize: 6,
      areaStyle: { color: '#F5F0E8', opacity: .9 } }],
  } : null)

  useChart(funnelRef, funnel.length ? {
    tooltip: { trigger: 'item' },
    title: { text: '客户生命周期', left: 4, top: 6, textStyle: { fontSize: 14, fontWeight: 700, color: '#18181B' } },
    series: [{ type: 'funnel', left: '10%', top: 48, bottom: 10, width: '80%', minSize: '24%',
      label: { formatter: p => `${p.name}  ${p.value}%`, color: '#57534E' },
      itemStyle: { borderColor: '#fff', borderWidth: 2 },
      color: ['#18181B', '#44403C', '#78716C', '#A8A29E', '#D6D3D1'],
      data: funnel.map((s, i) => ({ name: s.stage, value: Number(s.rate) })) }],
  } : null)

  useChart(pieRef, status.length ? {
    tooltip: { trigger: 'item' },
    title: { text: '预约状态分布', left: 4, top: 6, textStyle: { fontSize: 14, fontWeight: 700, color: '#18181B' } },
    legend: { bottom: 4, textStyle: { color: '#71717A' } },
    color: INK,
    series: [{ type: 'pie', radius: ['44%', '68%'], center: ['50%', '54%'],
      itemStyle: { borderRadius: 6, borderColor: '#fff', borderWidth: 2 },
      label: { formatter: '{b}: {c}', color: '#57534E' },
      data: status }],
  } : null)

  if (error) return <Alert type="error" showIcon message="数据加载失败" description={error} />
  if (!data) return <div style={{ textAlign: 'center', padding: 80 }}><Spin size="large" /></div>

  const kpis = [
    { title: '业务记录总数', value: data.ov.total_records, suffix: '' },
    { title: '到诊率', value: km.appointment_arrival_rate ?? '-', suffix: '%' },
    { title: '爽约率', value: km.no_show_rate ?? '-', suffix: '%' },
    { title: '成交转化率', value: km.conversion_rate ?? '-', suffix: '%' },
    { title: '平均满意度', value: km.avg_satisfaction ?? '-', suffix: '/5' },
    { title: '待处理数据问题', value: data.ov.open_issues?.open ?? '-', suffix: '' },
  ]

  return (
    <div>
      <Row gutter={[14, 14]}>
        {kpis.map(k => (
          <Col span={4} key={k.title}>
            <Card styles={{ body: { padding: '16px 18px' } }} style={cardStyle}>
              <div style={{ fontSize: 12.5, color: '#71717A', letterSpacing: '.3px' }}>{k.title}</div>
              <div style={{ fontSize: 30, fontWeight: 800, color: '#18181B', fontVariantNumeric: 'tabular-nums', marginTop: 4 }}>
                {k.value}<span style={{ fontSize: 15, color: '#A1A1AA', fontWeight: 600 }}>{k.suffix}</span>
              </div>
            </Card>
          </Col>
        ))}
      </Row>
      <Row gutter={[14, 14]} style={{ marginTop: 14 }}>
        <Col span={12}><Card style={cardStyle}><div ref={monthlyRef} style={{ height: 300 }} /></Card></Col>
        <Col span={12}><Card style={cardStyle}><div ref={funnelRef} style={{ height: 300 }} /></Card></Col>
        <Col span={12}><Card style={cardStyle}><div ref={pieRef} style={{ height: 300 }} /></Card></Col>
        <Col span={12}>
          <Card title={<span style={{ fontSize: 14, color: '#18181B' }}>经营要点</span>} style={cardStyle}
            styles={{ body: { paddingTop: 8 } }}>
            <ul style={{ lineHeight: 2.3, color: '#52525B', paddingLeft: 18, margin: 0, fontSize: 13.5 }}>
              <li>到诊率 {km.appointment_arrival_rate ?? '-'}%：反映预约质量与提醒机制</li>
              <li>爽约率 {km.no_show_rate ?? '-'}%：高的渠道与时段应加强提醒</li>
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
