from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


NUMERIC_COLUMNS = [
    "unique_customers",
    "total_attributed_purchases",
    "total_attributed_units",
    "total_attributed_sales",
    "click_attributed_customers",
    "click_attributed_purchases",
    "click_attributed_units",
    "click_attributed_sales",
    "view_attributed_customers",
    "view_attributed_purchases",
    "view_attributed_units",
    "view_attributed_sales",
    "cross_sell_sales",
    "cross_sell_customers",
    "cross_sell_sales_pct_of_adv_asin",
]

REQUIRED_PRODUCT_COLUMNS = {
    "advertised_asin",
    "advertised_product_name",
    "purchased_asin",
    "purchased_product_name",
    "purchase_type",
    *NUMERIC_COLUMNS,
}


def clean_frame(path: Path, require_campaign: bool = False) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = set(REQUIRED_PRODUCT_COLUMNS)
    if require_campaign:
        required.add("campaign")
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")

    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)

    for column in [
        "advertised_asin",
        "advertised_product_name",
        "purchased_asin",
        "purchased_product_name",
        "purchase_type",
    ] + (["campaign"] if require_campaign else []):
        frame[column] = frame[column].fillna("").astype(str).str.strip()
    return frame


def label(name: str, asin: str) -> str:
    display = name.strip() if name and name.strip() else asin.strip()
    return f"{display} ({asin})" if display and asin and display != asin else display


def records(frame: pd.DataFrame) -> list[dict]:
    cleaned = frame.replace({np.nan: None, np.inf: None, -np.inf: None})
    return cleaned.to_dict(orient="records")


def make_payload(product: pd.DataFrame, campaign: pd.DataFrame) -> dict:
    visible = product[(product.advertised_asin != "") & (product.purchased_asin != "")].copy()
    product_cross = visible[visible.purchase_type.eq("Cross-Sell")].copy()

    product_cross["advertised_label"] = [
        label(n, a) for n, a in zip(product_cross.advertised_product_name, product_cross.advertised_asin)
    ]
    product_cross["purchased_label"] = [
        label(n, a) for n, a in zip(product_cross.purchased_product_name, product_cross.purchased_asin)
    ]

    advertised_names = (
        visible.sort_values(["advertised_asin", "advertised_product_name"])
        .groupby("advertised_asin", as_index=False)
        .agg(advertised_product_name=("advertised_product_name", "last"))
    )

    attributed_by_advertised = (
        visible.groupby("advertised_asin", as_index=False)
        .agg(visible_attributed_sales=("total_attributed_sales", "sum"))
    )
    same_product_by_advertised = (
        visible[visible.purchase_type.eq("Same Product")]
        .groupby("advertised_asin", as_index=False)
        .agg(same_product_sales=("total_attributed_sales", "sum"))
    )
    traffic = (
        product_cross.groupby("advertised_asin", as_index=False)
        .agg(
            cross_sell_sales=("cross_sell_sales", "sum"),
            pair_customer_count=("cross_sell_customers", "sum"),
            units=("total_attributed_units", "sum"),
            purchased_asin_breadth=("purchased_asin", "nunique"),
            click_sales=("click_attributed_sales", "sum"),
            view_sales=("view_attributed_sales", "sum"),
        )
        .merge(attributed_by_advertised, on="advertised_asin", how="left")
        .merge(same_product_by_advertised, on="advertised_asin", how="left")
        .merge(advertised_names, on="advertised_asin", how="left")
    )
    traffic["same_product_sales"] = traffic["same_product_sales"].fillna(0)
    traffic["cross_sell_share"] = np.where(
        traffic.visible_attributed_sales > 0,
        traffic.cross_sell_sales / traffic.visible_attributed_sales,
        0,
    )
    top_purchased = (
        product_cross.sort_values(["advertised_asin", "cross_sell_sales"], ascending=[True, False])
        .groupby("advertised_asin", as_index=False)
        .first()[["advertised_asin", "purchased_asin", "purchased_product_name", "cross_sell_sales"]]
        .rename(
            columns={
                "purchased_asin": "top_purchased_asin",
                "purchased_product_name": "top_purchased_product_name",
                "cross_sell_sales": "top_purchased_sales",
            }
        )
    )
    traffic = traffic.merge(top_purchased, on="advertised_asin", how="left")
    traffic["top_purchased_label"] = [
        label(n or "", a or "")
        for n, a in zip(traffic.top_purchased_product_name, traffic.top_purchased_asin)
    ]
    traffic["advertised_label"] = [
        label(n, a) for n, a in zip(traffic.advertised_product_name, traffic.advertised_asin)
    ]
    traffic = traffic.sort_values(["cross_sell_sales", "purchased_asin_breadth"], ascending=[False, False])
    traffic["rank"] = range(1, len(traffic) + 1)

    pairs = (
        product_cross.groupby(
            [
                "advertised_asin",
                "advertised_product_name",
                "advertised_label",
                "purchased_asin",
                "purchased_product_name",
                "purchased_label",
            ],
            as_index=False,
        )
        .agg(
            sales=("cross_sell_sales", "sum"),
            pair_customer_count=("cross_sell_customers", "sum"),
            units=("total_attributed_units", "sum"),
            purchases=("total_attributed_purchases", "sum"),
            click_sales=("click_attributed_sales", "sum"),
            view_sales=("view_attributed_sales", "sum"),
        )
        .sort_values("sales", ascending=False)
    )

    campaign_visible = campaign[
        (campaign.campaign != "")
        & (campaign.advertised_asin != "")
        & (campaign.purchased_asin != "")
    ].copy()
    campaign_visible["advertised_label"] = [
        label(n, a) for n, a in zip(campaign_visible.advertised_product_name, campaign_visible.advertised_asin)
    ]
    campaign_visible["purchased_label"] = [
        label(n, a) for n, a in zip(campaign_visible.purchased_product_name, campaign_visible.purchased_asin)
    ]

    campaign_total = (
        campaign_visible.groupby(["advertised_asin", "campaign"], as_index=False)
        .agg(total_attributed_sales=("total_attributed_sales", "sum"))
    )
    campaign_cross = campaign_visible[campaign_visible.purchase_type.eq("Cross-Sell")].copy()
    campaign_cross_summary = (
        campaign_cross.groupby(["advertised_asin", "campaign"], as_index=False)
        .agg(
            cross_sell_sales=("cross_sell_sales", "sum"),
            pair_customer_count=("cross_sell_customers", "sum"),
            units=("total_attributed_units", "sum"),
            click_sales=("click_attributed_sales", "sum"),
            view_sales=("view_attributed_sales", "sum"),
            purchased_asin_breadth=("purchased_asin", "nunique"),
        )
    )
    campaign_summary = campaign_total.merge(
        campaign_cross_summary, on=["advertised_asin", "campaign"], how="left"
    ).fillna(0)
    campaign_summary["cross_sell_share"] = np.where(
        campaign_summary.total_attributed_sales > 0,
        campaign_summary.cross_sell_sales / campaign_summary.total_attributed_sales,
        0,
    )
    campaign_summary = campaign_summary.sort_values(
        ["advertised_asin", "cross_sell_sales", "total_attributed_sales"],
        ascending=[True, False, False],
    )

    campaign_pairs = (
        campaign_cross.groupby(
            [
                "advertised_asin",
                "campaign",
                "purchased_asin",
                "purchased_product_name",
                "purchased_label",
            ],
            as_index=False,
        )
        .agg(
            sales=("cross_sell_sales", "sum"),
            pair_customer_count=("cross_sell_customers", "sum"),
            units=("total_attributed_units", "sum"),
            purchases=("total_attributed_purchases", "sum"),
            click_sales=("click_attributed_sales", "sum"),
            view_sales=("view_attributed_sales", "sum"),
        )
        .sort_values("sales", ascending=False)
    )

    raw_total = float(product.total_attributed_sales.sum())
    raw_cross = float(product.loc[product.purchase_type.eq("Cross-Sell"), "cross_sell_sales"].sum())
    visible_cross = float(product_cross.cross_sell_sales.sum())
    suppressed_cross = raw_cross - visible_cross
    campaign_raw_cross = float(
        campaign.loc[campaign.purchase_type.eq("Cross-Sell"), "cross_sell_sales"].sum()
    )
    campaign_visible_cross = float(campaign_cross.cross_sell_sales.sum())
    campaign_suppressed_cross = campaign_raw_cross - campaign_visible_cross

    max_product_recon = float(
        (
            product.total_attributed_sales
            - product.click_attributed_sales
            - product.view_attributed_sales
        ).abs().max()
    )
    max_campaign_recon = float(
        (
            campaign.total_attributed_sales
            - campaign.click_attributed_sales
            - campaign.view_attributed_sales
        ).abs().max()
    )

    return {
        "meta": {
            "period": "Jan–Jun 2026",
            "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "product_rows": int(len(product)),
            "campaign_rows": int(len(campaign)),
            "raw_total_attributed_sales": raw_total,
            "raw_cross_sell_sales": raw_cross,
            "visible_cross_sell_sales": visible_cross,
            "suppressed_cross_sell_sales": suppressed_cross,
            "suppressed_cross_sell_share": suppressed_cross / raw_cross if raw_cross else 0,
            "campaign_raw_cross_sell_sales": campaign_raw_cross,
            "campaign_visible_cross_sell_sales": campaign_visible_cross,
            "campaign_suppressed_cross_sell_sales": campaign_suppressed_cross,
            "campaign_suppressed_cross_sell_share": campaign_suppressed_cross / campaign_raw_cross
            if campaign_raw_cross
            else 0,
            "product_click_view_max_gap": max_product_recon,
            "campaign_click_view_max_gap": max_campaign_recon,
        },
        "traffic": records(traffic),
        "pairs": records(pairs),
        "campaign_summary": records(campaign_summary),
        "campaign_pairs": records(campaign_pairs),
    }


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cross-Sell Review</title>
<style>
:root{--ink:#172033;--muted:#667085;--line:#e5e9f0;--soft:#f6f8fb;--blue:#1f5f8b;--blue2:#3c82b6;--gold:#d8911b;--white:#fff;--shadow:0 10px 30px rgba(20,35,60,.06)}
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:var(--ink);font:14px/1.45 Inter,Segoe UI,Arial,sans-serif}header{background:linear-gradient(135deg,#153f60,#1f5f8b);color:white;padding:30px max(24px,calc((100vw - 1440px)/2));box-shadow:var(--shadow)}
header h1{margin:0 0 6px;font-size:30px;letter-spacing:0}header p{margin:0;color:#dbeaf5}main{max-width:1440px;margin:0 auto;padding:24px}.warning{border:1px solid #f0d49a;background:#fff9e9;color:#704b08;padding:12px 14px;border-radius:12px;margin-bottom:18px}.section{background:var(--white);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow);padding:20px;margin-bottom:20px}.section h2{font-size:21px;margin:0 0 4px}.section h3{font-size:15px;margin:0 0 10px}.subtitle{color:var(--muted);margin-bottom:18px}.grid-2{display:grid;grid-template-columns:minmax(320px,.86fr) minmax(0,1.32fr);gap:20px}.grid-2>*{min-width:0}.controls{display:grid;grid-template-columns:minmax(260px,1.4fr) minmax(260px,1.4fr) minmax(140px,.55fr) minmax(150px,.6fr);gap:12px;align-items:end;margin:14px 0 18px}.control{display:flex;flex-direction:column;gap:5px;min-width:0}.control label{font-size:12px;font-weight:650;color:#485167}.control select,.control input{appearance:none;border:1px solid #cfd6e2;background:white;border-radius:9px;padding:9px 11px;color:var(--ink);min-height:38px;width:100%}.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:16px 0}.kpi{background:var(--soft);border:1px solid var(--line);border-radius:12px;padding:14px;min-width:0}.kpi .label{color:var(--muted);font-size:12px}.kpi .value{font-size:24px;font-weight:750;margin-top:3px;letter-spacing:0;white-space:nowrap}.kpi .note{font-size:11px;color:var(--muted);margin-top:3px}.chart{height:420px}.bar-row{display:grid;grid-template-columns:minmax(170px,260px) minmax(90px,1fr) 92px;gap:10px;align-items:center;margin:10px 0}.bar-label{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.bar-track{height:18px;background:#edf2f7;border-radius:5px;overflow:hidden}.bar-fill{height:100%;background:var(--blue2);border:1px solid var(--blue);border-radius:5px}.bar-value{text-align:right;font-variant-numeric:tabular-nums;font-weight:650}.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:12px;max-width:100%}.traffic-wrap{height:420px;align-self:start;margin-top:10px}table{border-collapse:collapse;width:100%;min-width:680px;table-layout:fixed}th,td{padding:10px 11px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{background:#f8fafc;color:#475467;font-size:11px;text-transform:uppercase;letter-spacing:.035em;position:sticky;top:0;z-index:2}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}tbody tr:hover{background:#f7fbff}tbody tr.selected{background:#e9f3fa}.clickable{cursor:pointer}.product{font-weight:620;display:block;overflow:hidden;text-overflow:ellipsis}.asin{display:block;color:var(--muted);font-size:11px;margin-top:2px;white-space:nowrap}.traffic-table{min-width:0;font-size:12px}.traffic-table th,.traffic-table td{padding:8px 8px}.traffic-table th{font-size:10px;letter-spacing:.02em}.traffic-table th:nth-child(1),.traffic-table td:nth-child(1){width:31%}.traffic-table th:nth-child(2),.traffic-table td:nth-child(2){width:16%}.traffic-table th:nth-child(3),.traffic-table td:nth-child(3){width:16%}.traffic-table th:nth-child(4),.traffic-table td:nth-child(4){width:11%}.traffic-table th:nth-child(5),.traffic-table td:nth-child(5){width:26%}.traffic-table .product{white-space:normal}.traffic-table .asin{font-size:10px}.flow-table th:nth-child(1),.flow-table td:nth-child(1){width:34%}.campaign-table th:nth-child(1),.campaign-table td:nth-child(1){width:34%;word-break:break-word}.mini-note{color:var(--muted);font-size:12px;margin:10px 0}.split{display:grid;grid-template-columns:1fr;gap:18px}.split>div{min-width:0}.footnotes{color:#566176;font-size:12px}.footnotes li{margin:6px 0}.source{padding-top:12px;border-top:1px solid var(--line);color:var(--muted);font-size:11px}.no-data{padding:34px;text-align:center;color:var(--muted)}
@media(max-width:1100px){.grid-2{grid-template-columns:1fr}.controls{grid-template-columns:1fr 1fr}.kpis{grid-template-columns:repeat(2,1fr)}}@media(max-width:640px){:root{}header{padding:22px 14px}main{padding:12px}.section{padding:14px}.controls{grid-template-columns:1fr}.kpis{grid-template-columns:1fr}.bar-row{grid-template-columns:140px 1fr 78px}table{min-width:640px}}
</style>
</head>
<body>
<header>
  <h1>Cross-Sell Review</h1>
  <p>Attributed product flows and campaign context - Jan–Jun 2026</p>
</header>
<main>
  <div class="warning" id="coverageWarning"></div>

  <section class="section">
    <h2>1. Traffic Drivers</h2>
    <div class="subtitle">Advertised ASINs ranked by visible cross-sell sales. Customer counts are pair-level counts and are not unique across purchased products.</div>
    <div class="grid-2">
      <div><div id="trafficBars" class="chart"></div></div>
      <div class="table-wrap traffic-wrap"><table class="traffic-table"><thead><tr><th>Advertised Product</th><th class="num">Same Product Sales</th><th class="num">Cross-sell Sales</th><th class="num">Cross-sell %</th><th>Top Purchased Product</th></tr></thead><tbody id="trafficTable"></tbody></table></div>
    </div>
  </section>

  <section class="section">
    <h2>2. Selected-ASIN Product and Campaign Flows</h2>
    <div class="subtitle">Choose an advertised ASIN, then optionally select a named campaign to narrow the visible product flows.</div>
    <div class="controls">
      <div class="control wide"><label for="flowAdv">Advertised ASIN</label><select id="flowAdv"></select></div>
      <div class="control wide"><label for="flowCampaign">Campaign</label><select id="flowCampaign"></select></div>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="label">Cross-sell sales</div><div class="value" id="flowSales">-</div><div class="note" id="flowSalesNote"></div></div>
      <div class="kpi"><div class="label">Pair customer count</div><div class="value" id="flowCustomers">-</div><div class="note">Not unique across product pairs</div></div>
      <div class="kpi"><div class="label">Attributed units</div><div class="value" id="flowUnits">-</div><div class="note">Visible cross-sell flows</div></div>
      <div class="kpi"><div class="label">Purchased ASINs</div><div class="value" id="flowBreadth">-</div><div class="note">Distinct visible products</div></div>
    </div>
    <div id="flowScopeNote" class="mini-note"></div>
    <div class="split">
      <div>
        <h3>Top Attributed Product Flows</h3>
        <div class="table-wrap"><table class="flow-table"><thead><tr><th>Purchased product</th><th class="num">Sales</th><th class="num">Pair customers</th><th class="num">Units</th><th class="num">Flow share</th><th class="num">Click sales</th><th class="num">View sales</th></tr></thead><tbody id="flowTable"></tbody></table></div>
      </div>
      <div>
        <h3>Campaign Performance for Selected ASIN</h3>
        <div class="table-wrap"><table class="campaign-table"><thead><tr><th>Campaign</th><th class="num">Cross-sell sales</th><th class="num">Attributed sales</th><th class="num">Cross-sell share</th><th class="num">Pair customers</th><th class="num">Click sales</th><th class="num">View sales</th></tr></thead><tbody id="campaignTable"></tbody></table></div>
      </div>
    </div>
  </section>

  <section class="section footnotes">
    <h2>How to Read This Draft</h2>
    <ul>
      <li>Attributed flows do not prove that two products were purchased in the same order.</li>
      <li>Campaign results indicate where attributed sales appeared; they do not prove incremental campaign impact.</li>
      <li>“All campaigns” uses the product-level export for better ASIN-pair coverage. A selected campaign uses the campaign-level export and may show fewer flows because of AMC privacy suppression.</li>
      <li>Suppressed rows remain in the coverage warning only and are never allocated to a product or campaign.</li>
      <li>Products are displayed exactly as supplied in the source files.</li>
    </ul>
    <div class="source">Sources: Quarterly_Data/2026.1-2026.6_crosssell.csv (product views) and Quarterly_Data/2026.1-2026.6_crossell_campaign.csv (campaign detail).</div>
  </section>
</main>
<script>
window.CROSS_SELL_DATA=__PAYLOAD__;
const D=window.CROSS_SELL_DATA,$=id=>document.getElementById(id);
const money=v=>new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',maximumFractionDigits:0}).format(Number(v)||0);
const money2=v=>new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',minimumFractionDigits:2,maximumFractionDigits:2}).format(Number(v)||0);
const int=v=>new Intl.NumberFormat('en-US',{maximumFractionDigits:0}).format(Number(v)||0);
const pct=v=>new Intl.NumberFormat('en-US',{style:'percent',maximumFractionDigits:1}).format(Number(v)||0);
const compact=v=>new Intl.NumberFormat('en-US',{notation:'compact',maximumFractionDigits:1}).format(Number(v)||0);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const productCell=(name,asin)=>`<span class="product">${esc(name||asin)}</span><span class="asin">${esc(asin)}</span>`;
function option(value,text){return `<option value="${esc(value)}">${esc(text)}</option>`}
function init(){
  $('coverageWarning').innerHTML=`<b>Coverage warning:</b> ${money2(D.meta.suppressed_cross_sell_sales)} (${pct(D.meta.suppressed_cross_sell_share)}) of product-export cross-sell sales has no visible ASIN pair. At campaign grain, ${money2(D.meta.campaign_suppressed_cross_sell_sales)} (${pct(D.meta.campaign_suppressed_cross_sell_share)}) is not available for named, visible ASIN-pair analysis.`;
  const advs=D.traffic.map(x=>({value:x.advertised_asin,text:x.advertised_label}));
  $('flowAdv').innerHTML=advs.map(x=>option(x.value,x.text)).join('');
  renderTraffic();
  updateCampaignOptions();
  renderFlowSection();
  $('flowAdv').addEventListener('change',()=>{updateCampaignOptions();renderFlowSection()});
  $('flowCampaign').addEventListener('change',renderFlowSection);
}
function renderTraffic(){
  const rows=D.traffic.slice(0,12),max=Math.max(...rows.map(x=>x.cross_sell_sales),1);
  $('trafficBars').innerHTML=rows.map(r=>`<div class="bar-row" title="${esc(r.advertised_label)}"><div class="bar-label">${esc(r.advertised_product_name||r.advertised_asin)}</div><div class="bar-track"><div class="bar-fill" style="width:${Math.max(2,r.cross_sell_sales/max*100)}%"></div></div><div class="bar-value">${money(r.cross_sell_sales)}</div></div>`).join('');
  $('trafficTable').innerHTML=D.traffic.slice(0,30).map(r=>`<tr><td>${productCell(r.advertised_product_name,r.advertised_asin)}</td><td class="num">${money2(r.same_product_sales)}</td><td class="num">${money2(r.cross_sell_sales)}</td><td class="num">${pct(r.cross_sell_share)}</td><td>${r.top_purchased_asin?productCell(r.top_purchased_product_name,r.top_purchased_asin):'-'}</td></tr>`).join('');
}
function updateCampaignOptions(){
  const adv=$('flowAdv').value,current=$('flowCampaign').value;
  const campaigns=D.campaign_summary.filter(r=>r.advertised_asin===adv&&r.cross_sell_sales>0).sort((a,b)=>b.cross_sell_sales-a.cross_sell_sales);
  $('flowCampaign').innerHTML=option('','All campaigns - product export')+campaigns.map(r=>option(r.campaign,`${r.campaign} - ${money(r.cross_sell_sales)}`)).join('');
  if(campaigns.some(r=>r.campaign===current))$('flowCampaign').value=current;
}
function renderFlowSection(){
  const adv=$('flowAdv').value,campaign=$('flowCampaign').value;
  let rows=campaign?D.campaign_pairs.filter(r=>r.advertised_asin===adv&&r.campaign===campaign):D.pairs.filter(r=>r.advertised_asin===adv);
  rows=[...rows].sort((a,b)=>b.sales-a.sales);const total=rows.reduce((s,r)=>s+r.sales,0),customers=rows.reduce((s,r)=>s+r.pair_customer_count,0),units=rows.reduce((s,r)=>s+r.units,0),breadth=new Set(rows.map(r=>r.purchased_asin)).size;
  $('flowSales').textContent=money2(total);$('flowCustomers').textContent=int(customers);$('flowUnits').textContent=int(units);$('flowBreadth').textContent=int(breadth);
  $('flowSalesNote').textContent=campaign?'Selected campaign, visible pairs':'All campaigns, product export';
  $('flowScopeNote').textContent=campaign?`Selected campaign: ${campaign}. Product flows use campaign-level visible rows and may be reduced by privacy suppression.`:'All campaigns uses the product-level export, which preserves more visible ASIN-pair detail.';
  $('flowTable').innerHTML=rows.length?rows.slice(0,50).map(r=>`<tr><td>${productCell(r.purchased_product_name,r.purchased_asin)}</td><td class="num">${money2(r.sales)}</td><td class="num">${int(r.pair_customer_count)}</td><td class="num">${int(r.units)}</td><td class="num">${pct(total?r.sales/total:0)}</td><td class="num">${money2(r.click_sales)}</td><td class="num">${money2(r.view_sales)}</td></tr>`).join(''):'<tr><td colspan="7" class="no-data">No visible product flows for this selection.</td></tr>';
  const campaigns=D.campaign_summary.filter(r=>r.advertised_asin===adv&&r.cross_sell_sales>0).sort((a,b)=>b.cross_sell_sales-a.cross_sell_sales);
  $('campaignTable').innerHTML=campaigns.length?campaigns.map(r=>`<tr class="clickable ${campaign===r.campaign?'selected':''}" data-campaign="${esc(r.campaign)}"><td>${esc(r.campaign)}</td><td class="num">${money2(r.cross_sell_sales)}</td><td class="num">${money2(r.total_attributed_sales)}</td><td class="num">${pct(r.cross_sell_share)}</td><td class="num">${int(r.pair_customer_count)}</td><td class="num">${money2(r.click_sales)}</td><td class="num">${money2(r.view_sales)}</td></tr>`).join(''):'<tr><td colspan="7" class="no-data">No named, visible campaign rows for this ASIN.</td></tr>';
  document.querySelectorAll('#campaignTable tr[data-campaign]').forEach(tr=>tr.addEventListener('click',()=>{$('flowCampaign').value=tr.dataset.campaign;renderFlowSection()}));
}
init();
</script>
</body>
</html>'''


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the standalone cross-sell review HTML.")
    parser.add_argument("--product", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    product = clean_frame(args.product)
    campaign = clean_frame(args.campaign, require_campaign=True)
    payload = make_payload(product, campaign)
    html = HTML_TEMPLATE.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")

    print(json.dumps({
        "output": str(args.output),
        "bytes": args.output.stat().st_size,
        "product_rows": payload["meta"]["product_rows"],
        "campaign_rows": payload["meta"]["campaign_rows"],
        "total_attributed_sales": round(payload["meta"]["raw_total_attributed_sales"], 2),
        "cross_sell_sales": round(payload["meta"]["raw_cross_sell_sales"], 2),
        "visible_cross_sell_sales": round(payload["meta"]["visible_cross_sell_sales"], 2),
        "suppressed_cross_sell_sales": round(payload["meta"]["suppressed_cross_sell_sales"], 2),
        "campaign_cross_sell_sales": round(payload["meta"]["campaign_raw_cross_sell_sales"], 2),
        "campaign_visible_cross_sell_sales": round(payload["meta"]["campaign_visible_cross_sell_sales"], 2),
        "traffic_rows": len(payload["traffic"]),
        "pair_rows": len(payload["pairs"]),
        "campaign_summary_rows": len(payload["campaign_summary"]),
        "campaign_pair_rows": len(payload["campaign_pairs"]),
        "max_product_click_view_gap": payload["meta"]["product_click_view_max_gap"],
        "max_campaign_click_view_gap": payload["meta"]["campaign_click_view_max_gap"],
    }, indent=2))


if __name__ == "__main__":
    main()
