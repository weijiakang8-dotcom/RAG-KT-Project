import React, { useState } from 'react'
import { Card, Select, Button, Row, Col, Statistic, Tag, Alert, Space, Steps, message, Divider } from 'antd'
import { runQuality, fixQuality } from '../api.js'

const ENTITIES = {
  customers: '客户档案', appointments: '预约记录', consultations: '咨询记录',
  treatments: '治疗项目', follow_ups: '随访记录',
}
const SEV = { high: 'error', medium: 'warning', low: 'default' }
const SEV_CN = { high: '严重', medium: '中等', low: '轻微' }
const RULE_CN = {
  customers_pk: '客户编号重复', customers_missing_phone: '电话信息缺失', customers_missing_age: '年龄信息缺失',
  customers_age_range: '年龄超出合理范围', customers_consent_enum: '同意状态不规范',
  customers_channel_enum: '来源渠道不规范', customers_date: '日期格式不统一', customers_pii: '存在敏感信息',
  appointments_pk: '预约编号重复', appointments_fk_orphan: '咨询师不存在', appointments_time_logic: '到诊早于预约',
  consultations_pk: '咨询编号重复', consultations_fk_orphan: '客户不存在', consultations_bool: '成交标记格式错误',
  treatments_pk: '项目编号重复', treatments_fk_orphan: '客户/操作人员不存在', treatments_enum: '项目类型不规范',
  follow_ups_pk: '随访编号重复', follow_ups_bool: '标记格式错误', follow_ups_satisfaction: '满意度超出 1-5 分',
}
const cardStyle = { borderRadius: 12, border: '1px solid #E4E4E7', boxShadow: '0 1px 3px rgba(24,24,27,.04)' }

export default function Health() {
  const [entity, setEntity] = useState('customers')
  const [phase, setPhase] = useState('before')
  const [report, setReport] = useState(null)
  const [after, setAfter] = useState(null)
  const [loading, setLoading] = useState(false)
  const [fixing, setFixing] = useState(false)

  const run = async () => {
    setLoading(true)
    try {
      const r = await runQuality({ entity, rule_set: 'clinic_canonical', phase })
      setReport(r)
      setAfter(null)
    } catch (e) { message.error('体检失败：' + e) }
    setLoading(false)
  }

  const fix = async () => {
    setFixing(true)
    try {
      const r = await fixQuality()
      setAfter(r.after[entity])
      message.success('修复完成，已重新体检')
    } catch (e) { message.error('修复失败：' + e) }
    setFixing(false)
  }

  const issues = (report?.results || []).filter(r => r.status !== 'passed')
  const scoreColor = s => s >= 90 ? '#15803D' : s >= 70 ? '#B45309' : '#B91C1C'

  return (
    <div>
      <Card style={{ ...cardStyle, marginBottom: 14 }}>
        <Space wrap size="large">
          <span style={{ color: '#52525B' }}>业务数据：
            <Select style={{ width: 170, marginLeft: 6 }} value={entity} onChange={setEntity}
              options={Object.entries(ENTITIES).map(([k, v]) => ({ value: k, label: v }))} />
          </span>
          <span style={{ color: '#52525B' }}>数据版本：
            <Select style={{ width: 150, marginLeft: 6 }} value={phase} onChange={setPhase}
              options={[{ value: 'before', label: '原始数据' }, { value: 'after', label: '治理后数据' }]} />
          </span>
          <Button type="primary" loading={loading} onClick={run} style={{ background: '#18181B' }}>开始体检</Button>
        </Space>
        <div style={{ marginTop: 12, color: '#A1A1AA', fontSize: 12 }}>
          体检式检查数据：缺失、重复、外键失联、类型与枚举异常、日期格式、时间逻辑、异常值、敏感信息——全部本地计算。
        </div>
      </Card>

      {report && (
        <>
          <Row gutter={[14, 14]}>
            <Col span={6}>
              <Card style={{ ...cardStyle, borderTop: `3px solid ${scoreColor(report.score)}` }}>
                <Statistic title="数据健康分" value={report.score} suffix="/100"
                  valueStyle={{ color: scoreColor(report.score), fontWeight: 800, fontVariantNumeric: 'tabular-nums' }} />
                <Tag color={report.status === 'passed' ? 'success' : report.status === 'warning' ? 'warning' : 'error'} style={{ marginTop: 6 }}>
                  {report.status === 'passed' ? '总体正常' : report.status === 'warning' ? '有提醒项' : '存在问题'}
                </Tag>
              </Card>
            </Col>
            <Col span={6}><Card style={cardStyle}><Statistic title="正常项" value={report.summary?.passed} valueStyle={{ color: '#15803D' }} /></Card></Col>
            <Col span={6}><Card style={cardStyle}><Statistic title="提醒项" value={report.summary?.warning} valueStyle={{ color: '#B45309' }} /></Card></Col>
            <Col span={6}><Card style={cardStyle}><Statistic title="问题项" value={report.summary?.failed} valueStyle={{ color: '#B91C1C' }} /></Card></Col>
          </Row>

          <Card title={<span style={{ fontSize: 14, color: '#18181B' }}>{`发现 ${issues.length} 个需要处理的问题`}</span>}
            style={{ ...cardStyle, marginTop: 14 }} styles={{ body: { paddingTop: 12 } }}>
            {issues.length === 0 ? <Alert type="success" showIcon message="全部检查通过，数据很健康！" />
              : issues.map(r => (
                <div key={r.rule_id} style={{ border: '1px solid #ECECEE', borderLeft: `3px solid ${r.severity === 'high' ? '#B91C1C' : r.severity === 'medium' ? '#B45309' : '#A8A29E'}`, borderRadius: 10, padding: '12px 16px', marginBottom: 10, background: '#FAFAF9' }}>
                  <Space>
                    <b style={{ color: '#18181B' }}>{RULE_CN[r.rule_id] || r.rule_id}</b>
                    <Tag color={SEV[r.severity]}>{SEV_CN[r.severity]}</Tag>
                    <Tag>{r.status === 'passed' ? '正常' : r.status === 'warning' ? '提醒' : '异常'}</Tag>
                  </Space>
                  <div style={{ color: '#57534E', marginTop: 6, fontSize: 13 }}>{r.message}</div>
                  <div style={{ color: '#B45309', marginTop: 4, fontSize: 13 }}>建议：{r.suggestion}</div>
                </div>
              ))}
          </Card>

          <Card style={{ ...cardStyle, marginTop: 14 }}>
            <Steps size="small" current={after ? 2 : 1}
              items={[{ title: '发现问题' }, { title: '一键修复' }, { title: '复检对比' }]} />
            <div style={{ marginTop: 16 }}>
              <Button type="primary" size="large" loading={fixing} onClick={fix}
                style={{ minWidth: 170, background: '#18181B' }}>执行修复并复检</Button>
              {after && (
                <Space size="large" style={{ marginLeft: 36 }}>
                  <Statistic title="修复后健康分" value={after.score} suffix="/100"
                    valueStyle={{ color: scoreColor(after.score), fontWeight: 800, fontVariantNumeric: 'tabular-nums' }} />
                  <Statistic title="修复后问题项" value={after.summary?.failed}
                    valueStyle={{ color: after.summary?.failed > 0 ? '#B45309' : '#15803D' }} />
                  {report.score !== undefined && (
                    <Statistic title="分数变化" value={Math.round((after.score - report.score) * 10) / 10}
                      prefix={after.score >= report.score ? '+' : ''}
                      valueStyle={{ color: after.score >= report.score ? '#15803D' : '#B91C1C' }} />
                  )}
                </Space>
              )}
            </div>
          </Card>
        </>
      )}
      <Divider style={{ marginTop: 28, borderColor: '#ECECEE' }} />
      <div style={{ color: '#A1A1AA', fontSize: 12 }}>
        体检基于平台内置 23 条质量规则；修复为确定性操作（去重、掩码、枚举、日期、布尔、孤儿过滤），全程可审计。
      </div>
    </div>
  )
}
