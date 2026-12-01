"""Generate serverless_ai_spend.lvdash.json from spend.sql, requests.sql, unit_cost.sql (run from this folder)."""
import json
spend=open('spend.sql').read(); req=open('requests.sql').read(); unit=open('unit_cost.sql').read()
spend_wrapped = "SELECT *, CASE WHEN domain = 'AI' THEN list_usd END AS ai_usd FROM (\n" + spend + "\n)"
def lines(sql): return [l + "\n" for l in sql.strip().splitlines()]
datasets=[
 {"name":"ds_spend","displayName":"Serverless + AI spend","queryLines":lines(spend_wrapped)},
 {"name":"ds_requests","displayName":"Requests and tokens","queryLines":lines(req)},
 {"name":"ds_unit_cost","displayName":"Dedicated endpoint unit cost","queryLines":lines(unit)},
]
USD={"type":"number-currency","currencyCode":"USD","abbreviation":"compact","decimalPlaces":{"type":"max","places":1}}
NUM={"type":"number","abbreviation":"compact","decimalPlaces":{"type":"max","places":1}}
def text(name, md, y, h=1):
    return {"widget":{"name":name,"multilineTextboxSpec":{"lines":md}},"position":{"x":0,"y":y,"width":12,"height":h}}
def counter(name, ds, field, expr, title, fmt, period, x, y, w=3):
    q={"datasetName":ds,"fields":[{"name":field,"expression":expr},{"name":"daily(%s)"%period,"expression":'DATE_TRUNC("DAY", `%s`)'%period}],"disaggregated":False}
    return {"widget":{"name":name,"queries":[{"name":"main_query","query":q}],"spec":{"version":2,"widgetType":"counter",
      "encodings":{"value":{"fieldName":field,"displayName":title,"format":fmt},"period":{"fieldName":"daily(%s)"%period}},
      "frame":{"showTitle":True,"title":title}}},"position":{"x":x,"y":y,"width":w,"height":3}}
def bar_time(name, ds, datef, yfield, yexpr, colorf, title, fmt, x, y, w=12, h=6):
    fields=[{"name":"daily(%s)"%datef,"expression":'DATE_TRUNC("DAY", `%s`)'%datef},{"name":yfield,"expression":yexpr},{"name":colorf,"expression":"`%s`"%colorf}]
    return {"widget":{"name":name,"queries":[{"name":"main_query","query":{"datasetName":ds,"fields":fields,"disaggregated":False}}],
      "spec":{"version":3,"widgetType":"bar","encodings":{
        "x":{"fieldName":"daily(%s)"%datef,"scale":{"type":"temporal"},"displayName":"Date"},
        "y":{"fieldName":yfield,"scale":{"type":"quantitative"},"displayName":title,"format":fmt},
        "color":{"fieldName":colorf,"scale":{"type":"categorical"},"displayName":colorf}},
        "frame":{"showTitle":True,"title":title}}},"position":{"x":x,"y":y,"width":w,"height":h}}
def hbar(name, ds, catf, yfield, yexpr, title, fmt, x, y, w=6, h=6):
    fields=[{"name":catf,"expression":"`%s`"%catf},{"name":yfield,"expression":yexpr}]
    return {"widget":{"name":name,"queries":[{"name":"main_query","query":{"datasetName":ds,"fields":fields,"disaggregated":False}}],
      "spec":{"version":3,"widgetType":"bar","encodings":{
        "x":{"fieldName":yfield,"scale":{"type":"quantitative"},"displayName":title,"format":fmt},
        "y":{"fieldName":catf,"scale":{"type":"categorical"},"displayName":catf}},
        "frame":{"showTitle":True,"title":title}}},"position":{"x":x,"y":y,"width":w,"height":h}}
def table(name, ds, cols, title, x, y, w=6, h=7):
    # cols: (fieldName, expression, display, fmt or None)
    fields=[{"name":c[0],"expression":c[1]} for c in cols]
    enc=[dict({"fieldName":c[0],"displayName":c[2]}, **({"format":c[3]} if c[3] else {})) for c in cols]
    return {"widget":{"name":name,"queries":[{"name":"main_query","query":{"datasetName":ds,"fields":fields,"disaggregated":False}}],
      "spec":{"version":2,"widgetType":"table","encodings":{"columns":enc},"frame":{"showTitle":True,"title":title}}},
      "position":{"x":x,"y":y,"width":w,"height":h}}
def filt(name, title, bindings, kind="filter-multi-select", x=0, y=0, w=2):
    qs=[]; enc=[]
    for i,(ds,f) in enumerate(bindings):
        qn=f"{name}_{ds}"
        qs.append({"name":qn,"query":{"datasetName":ds,"fields":[{"name":f,"expression":f"`{f}`"}],"disaggregated":False}})
        enc.append({"fieldName":f,"displayName":title,"queryName":qn})
    return {"widget":{"name":name,"queries":qs,"spec":{"version":2,"widgetType":kind,"encodings":{"fields":enc},"frame":{"showTitle":True,"title":title}}},
            "position":{"x":x,"y":y,"width":w,"height":2}}

filters=[
 filt("f_date","Date",[("ds_spend","usage_date"),("ds_requests","request_date"),("ds_unit_cost","usage_date")],"filter-date-range-picker",0,0,4),
 filt("f_workspace","Workspace",[("ds_spend","workspace_id"),("ds_requests","workspace_id"),("ds_unit_cost","workspace_id")],x=4,y=0),
 filt("f_domain","Domain",[("ds_spend","domain")],x=6,y=0),
 filt("f_category","Category",[("ds_spend","category")],x=8,y=0),
 filt("f_policy","Usage policy",[("ds_spend","usage_policy_id")],x=10,y=0),
 filt("f_identity","Billed identity",[("ds_spend","billed_identity")],x=0,y=2),
 filt("f_project","Tag: project",[("ds_spend","tag_project")],x=2,y=2),
 filt("f_env","Tag: env",[("ds_spend","tag_env")],x=4,y=2),
 filt("f_cc","Tag: cost_center",[("ds_spend","tag_cost_center")],x=6,y=2),
 filt("f_endpoint","Endpoint",[("ds_requests","endpoint"),("ds_unit_cost","endpoint")],x=8,y=2),
 filt("f_requester","Requester",[("ds_requests","requester")],x=10,y=2),
]
p1=[
 text("t1",["## Serverless + AI spend\n","\n","List-price spend from `system.billing.usage` × `system.billing.list_prices` (last 90 days). Slice by usage policy, billed identity, and tags with the global filters. Model Serving bills the endpoint creator, not the caller; see **Tokens & users** for callers."],0,2),
 counter("k_total","ds_spend","sum(list_usd)","SUM(`list_usd`)","Total list spend",USD,"usage_date",0,2),
 counter("k_ai","ds_spend","sum(ai_usd)","SUM(`ai_usd`)","AI spend",USD,"usage_date",3,2),
 counter("k_untagged","ds_spend","sum(untagged_usd)","SUM(`untagged_usd`)","Spend without project / cost_center tag",USD,"usage_date",6,2),
 counter("k_nopolicy","ds_spend","sum(no_policy_usd)","SUM(`no_policy_usd`)","Spend without a usage policy",USD,"usage_date",9,2),
 bar_time("c_daily_domain","ds_spend","usage_date","sum(list_usd)","SUM(`list_usd`)","domain","Daily list spend by domain",USD,0,5,12,6),
 hbar("c_category","ds_spend","category","sum(list_usd)","SUM(`list_usd`)","Spend by category",USD,0,11,6,8),
 table("tb_policy","ds_spend",[("usage_policy_id","`usage_policy_id`","Usage policy",None),("sum(list_usd)","SUM(`list_usd`)","List $",USD),("sum(ai_usd)","SUM(`ai_usd`)","AI $",USD)],"Spend by usage policy",6,11,6,8),
 table("tb_identity","ds_spend",[("billed_identity","`billed_identity`","Billed identity",None),("domain","`domain`","Domain",None),("sum(list_usd)","SUM(`list_usd`)","List $",USD)],"Spend by billed identity",0,19,6,8),
 table("tb_resource","ds_spend",[("category","`category`","Category",None),("resource","`resource`","Resource (endpoint / app / job / warehouse)",None),("tag_project","`tag_project`","project",None),("sum(list_usd)","SUM(`list_usd`)","List $",USD)],"Top resources",6,19,6,8),
]
p2=[
 text("t2",["## Tokens & users\n","\n","Per-request usage from `system.serving.endpoint_usage` (endpoints with usage tracking on, including custom models) and `system.ai_gateway.usage` (Unity Gateway services). `app` comes from the caller's `usage_context` / `request_tags` (`application`, `app`, or `project`)."],0,2),
 counter("k_req","ds_requests","sum(requests)","SUM(`requests`)","Requests",NUM,"request_date",0,2),
 counter("k_out","ds_requests","sum(output_tokens)","SUM(`output_tokens`)","Output tokens",NUM,"request_date",3,2),
 counter("k_in","ds_requests","sum(input_tokens)","SUM(`input_tokens`)","Input tokens",NUM,"request_date",6,2),
 counter("k_users","ds_requests","countdistinct(requester)","COUNT(DISTINCT `requester`)","Distinct requesters",{"type":"number"},"request_date",9,2),
 bar_time("c_tokens","ds_requests","request_date","sum(output_tokens)","SUM(`output_tokens`)","source","Daily output tokens by source",NUM,0,5,12,6),
 table("tb_req_user","ds_requests",[("requester","`requester`","Requester",None),("sum(requests)","SUM(`requests`)","Requests",NUM),("sum(input_tokens)","SUM(`input_tokens`)","Input tokens",NUM),("sum(output_tokens)","SUM(`output_tokens`)","Output tokens",NUM)],"By requester",0,11,6,8),
 table("tb_req_ep","ds_requests",[("source","`source`","Source",None),("endpoint","`endpoint`","Endpoint / service",None),("app","`app`","App",None),("sum(requests)","SUM(`requests`)","Requests",NUM),("sum(output_tokens)","SUM(`output_tokens`)","Output tokens",NUM)],"By endpoint and app",6,11,6,8),
]
p3=[
 text("t3",["## Dedicated GPU / CPU endpoints (self-hosted SLMs)\n","\n","A provisioned endpoint bills per hour whatever its traffic. Compare billed dollars with tracked tokens: rising $/1M tokens or `no tracked traffic` days mean idle capacity, so scale to zero, shrink, or delete. Cold-start dollars are the `..._LAUNCH_...` SKUs from scale-to-zero restarts."],0,2),
 counter("k_ep_usd","ds_unit_cost","sum(list_usd)","SUM(`list_usd`)","Dedicated endpoint spend",USD,"usage_date",0,2,4),
 counter("k_ep_hours","ds_unit_cost","sum(billed_hours)","SUM(`billed_hours`)","Billed endpoint-hours",NUM,"usage_date",4,2,4),
 counter("k_ep_cold","ds_unit_cost","sum(cold_start_usd)","SUM(`cold_start_usd`)","Cold-start spend",USD,"usage_date",8,2,4),
 bar_time("c_ep_daily","ds_unit_cost","usage_date","sum(list_usd)","SUM(`list_usd`)","endpoint","Daily spend by endpoint",USD,0,5,12,6),
 table("tb_unit","ds_unit_cost",[("endpoint","`endpoint`","Endpoint",None),("tag_model_size","`tag_model_size`","model_size",None),("tag_precision","`tag_precision`","precision",None),
   ("sum(list_usd)","SUM(`list_usd`)","List $",USD),("sum(billed_hours)","SUM(`billed_hours`)","Billed hours",NUM),("sum(requests)","SUM(`requests`)","Requests",NUM),
   ("sum(output_tokens)","SUM(`output_tokens`)","Output tokens",NUM),("max(requesters)","MAX(`requesters`)","Max daily requesters",None)],"Endpoint unit economics",0,11,12,7),
]
dash={"datasets":datasets,"pages":[
 {"name":"filters","displayName":"Filters","pageType":"PAGE_TYPE_GLOBAL_FILTERS","layoutVersion":"GRID_V1","layout":filters},
 {"name":"spend","displayName":"Serverless + AI spend","pageType":"PAGE_TYPE_CANVAS","layoutVersion":"GRID_V1","layout":p1},
 {"name":"tokens","displayName":"Tokens & users","pageType":"PAGE_TYPE_CANVAS","layoutVersion":"GRID_V1","layout":p2},
 {"name":"endpoints","displayName":"Dedicated endpoints","pageType":"PAGE_TYPE_CANVAS","layoutVersion":"GRID_V1","layout":p3}],
 "uiSettings":{"theme":{"canvasBackgroundColor":{"light":"#FCFCFC","dark":"#1F272D"},"widgetBackgroundColor":{"light":"#FFFFFF","dark":"#11171C"},
   "widgetBorderColor":{"light":"#FFFFFF","dark":"#11171C"},"fontColor":{"light":"#11171C","dark":"#E8ECF0"},"selectionColor":{"light":"#2272B4","dark":"#8ACAFF"},
   "visualizationColors":["#0072B2","#E69F00","#009E73","#CC79A7","#D55E00","#56B4E9","#F0E442","#999999"],"widgetHeaderAlignment":"LEFT"}}}
json.dump(dash,open('serverless_ai_spend.lvdash.json','w'),indent=1)
print("ok", sum(len(p['layout']) for p in dash['pages']), "widgets")
