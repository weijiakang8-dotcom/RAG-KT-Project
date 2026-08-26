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
      setReport(prev => prev ? { ...prev, afterScore: r.after[entity]?.score } : prev)
      message.success('修复完成，已重新体检')
    } catch (e) { message.error('修复失败：' + e) }
    setFixing(false)
  }

  const issues = (report?.results || []).filter(r => r.status !== 'passed')
  const scoreColor = s => s >= 90 ? '#10B981' : s >= 70 ? '#F59E0B' : '#EF4444'

  return (
    <div>
      <Card style={{ borderRadius: 14, marginBottom: 16, boxShadow: '0 2px 10px rgba(22,40,62,.06)' }}>
        <Space wrap size="large">
          <span>业务数据：
            <Select style={{ width: 180 }} value={entity} onChange={setEntity}
              options={Object.entries(ENTITIES).map(([k, v]) => ({ value: k, label: v }))} />
          </span>
          <span>数据版本：
            <Select style={{ width: 160 }} value={phase} onChange={setPhase}
              options={[{ value: 'before', label: '原始数据' }, { value: 'after', label: '治理后数据' }]} />
          </span>
          <Button type="primary" loading={loading} onClick={run}>🔍 开始体检</Button>
        </Space>
        <div style={{ marginTop: 12, color: '#8A98AC', fontSize: 12 }}>
          像体检一样检查数据：缺失、重复、外键失联、类型/枚举异常、日期格式、时间逻辑、异常值、敏感信息——全部本地计算，无需联网。
        </div>
      </Card>

      {report && (
        <>
          <Row gutter={[16, 16]}>
            <Col span={6}>
              <Card style={{ borderRadius: 14, borderTop: `4px solid ${scoreColor(report.score)}` }}>
                <Statistic title="数据健康分" value={report.score} suffix="/100"
                  valueStyle={{ color: scoreColor(report.score), fontWeight: 800 }} />
                <Tag color={report.status === 'passed' ? 'success' : report.status === 'warning' ? 'warning' : 'error'} style={{ marginTop: 6 }}>
                  {report.status === 'passed' ? '总体正常' : report.status === 'warning' ? '有提醒项' : '存在问题'}
                </Tag>
              </Card>
            </Col>
            <Col span={6}><Card style={{ borderRadius: 14 }}><Statistic title="正常项" value={report.summary?.passed} valueStyle={{ color: '#10B981' }} /></Card></Col>
            <Col span={6}><Card style={{ borderRadius: 14 }}><Statistic title="提醒项" value={report.summary?.warning} valueStyle={{ color: '#F59E0B' }} /></Card></Col>
            <Col span={6}><Card style={{ borderRadius: 14 }}><Statistic title="问题项" value={report.summary?.failed} valueStyle={{ color: '#EF4444' }} /></Card></Col>
          </Row>

          <Card title={`发现 ${issues.length} 个需要处理的问题`} style={{ borderRadius: 14, marginTop: 16 }}>
            {issues.length === 0 ? <Alert type="success" showIcon message="全部检查通过，数据很健康！" />
              : issues.map(r => (
                <div key={r.rule_id} style={{ border: '1px solid #EDF0F5', borderLeft: `4px solid ${r.severity === 'high' ? '#EF4444' : r.severity === 'medium' ? '#F59E0B' : '#94A3B8'}`, borderRadius: 10, padding: '12px 16px', marginBottom: 10, background: '#FAFBFD' }}>
                  <Space>
                    <b>{RULE_CN[r.rule_id] || r.rule_id}</b>
                    <Tag color={SEV[r.severity]}>{SEV_CN[r.severity]}</Tag>
                    <Tag>{r.status === 'passed' ? '正常' : r.status === 'warning' ? '提醒' : '异常'}</Tag>
                  </Space>
                  <div style={{ color: '#5B6B84', marginTop: 6, fontSize: 13 }}>{r.message}</div>
                  <div style={{ color: '#2563EB', marginTop: 4, fontSize: 13 }}>💡 建议：{r.suggestion}</div>
                </div>
              ))}
          </Card>

          <Card style={{ borderRadius: 14, marginTop: 16 }}>
            <Steps size="small" current={after ? 2 : 1}
              items={[{ title: '发现问题' }, { title: '一键修复' }, { title: '复检对比' }]} />
            <div style={{ marginTop: 16 }}>
              <Button type="primary" size="large" loading={fixing} onClick={fix} style={{ minWidth: 180 }}>
                🛠️ 执行修复并复检
              </Button>
              {after && (
                <Space size="large" style={{ marginLeft: 32 }}>
                  <Statistic title="修复后健康分" value={after.score} suffix="/100" valueStyle={{ color: scoreColor(after.score), fontWeight: 800 }} />
                  <Statistic title="修复后问题项" value={after.summary?.failed} valueStyle={{ color: after.summary?.failed > 0 ? '#F59E0B' : '#10B981' }} />
                  {report.score !== undefined && (
                    <Statistic title="分数变化" value={Math.round((after.score - report.score) * 10) / 10}
                      prefix={after.score >= report.score ? '+' : ''}
                      valueStyle={{ color: after.score >= report.score ? '#10B981' : '#EF4444' }} />
                  )}
                </Space>
              )}
            </div>
          </Card>
        </>
      )}
      <Divider style={{ marginTop: 28 }} />
      <div style={{ color: '#9AA7BA', fontSize: 12 }}>
        体检基于平台内置 23 条质量规则；修复为确定性操作（去重/掩码/枚举/日期/布尔/孤儿过滤），全程可审计。
      </div>
    </div>
  )
}
