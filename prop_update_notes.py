"""Compact release notes for every prop, separate from routine grading dates."""
from pathlib import Path
import json,re
from html import escape
from datetime import date
from card_return_store import load_records,record_snapshot
from card_record_versions import CHECKPOINT_THROUGH, prop_record_version
ROOT=Path(__file__).resolve().parent
FILES=('goal_return_records.json','assist_return_records.json','points_return_records.json','special_return_records.json')
def _reviews():
 try:
  data=json.loads((ROOT/'prop_research_reviews.json').read_text(encoding='utf-8'))
  props=data.get('props',{}) if isinstance(data,dict) else {}
  return props if isinstance(props,dict) else {}
 except (OSError,ValueError,TypeError):return {}
def entries():
 # Share the cards' validated generation, including a newer synced cache.
 with record_snapshot():docs={f:load_records(ROOT/f) for f in FILES}
 reviews=_reviews();out=[]
 groups=[('Goals .5',FILES[0],lambda r:True,'Goals V4: five optional buff families, 20 new exact-parent records and reused Fractured Guard. All existing player routes and records preserved.'),('Assists .5',FILES[1],lambda r:True,'Assists V3: five player families, 23 levels and nine exact-parent optional buff families, including optimized GAA. Healthy existing routes and all records preserved.'),('Points .5',FILES[2],lambda r:r.get('line')==.5,'V6 Tank profiles and combos; Shattered Aegis optional GAA2.95+ buff. Healthy existing moves preserved.'),('Points 1.5',FILES[2],lambda r:r.get('line')==1.5 and not r.get('legacy'),'Existing 1.5 Tank routes preserved; V5 combined-record patch.'),('Shots 2.5',FILES[3],lambda r:r.get('market')=='SOG' and not r.get('research_monitor'),'SOG V3: steadier-minutes routes, Deadeye Precision and optional buffs. Healthy profiles preserved; Swipe/Rage/Paralysis archived from leads.'),('Power Play .5',FILES[3],lambda r:r.get('market')=='PPP','PP V3: two player routes + seven environment families on .55xG + Layer1;15point card floor, grouped levels, V1/V2 preserved. Table first, compact cards below.')]
 for label,file,select,note in groups:
  doc=docs[file];rs=[r for r in doc.get('moves',[]) if select(r)]
  versions=[]
  for r in rs:
   x=str(r.get('move_version_label') or doc.get('move_version_label') or '');m=re.search(r'V(\d+)',x)
   if m:versions.append(int(m.group(1)))
  v=max(versions,default=None);dates=[r.get('wired_on') or doc.get('wired_on') for r in rs];dates=[d for d in dates if d]
  review=reviews.get(label,{})
  if not isinstance(review,dict):review={}
  reviewed=review.get('reviewed_on')
  try:date.fromisoformat(reviewed)
  except (ValueError,TypeError):reviewed='Not recorded'
  through=doc.get('full_through')
  record_version=prop_record_version(label,through)
  out.append({'Prop':label,'Version':f'V{v}' if v else 'Tracked research',
              'Record version':record_version or '—',
              'Record checkpoint':CHECKPOINT_THROUGH if record_version else '—',
              'Rules last changed':max(dates) if dates else 'Date unavailable',
              'Last research review':reviewed,'Research results through':review.get('results_through'),
              'Reviewed version':review.get('version'),'Research scope':review.get('scope'),'Update':note,
              'Graded through':through or 'Unavailable'})
 return out
def render(st):
 st.caption('⚔️ Board display V18 · Dec 17 · Points 1.5 lead review through Dec 16. Stonewall II is tracking only in Inspect.')
 st.caption('Historical move rates describe matched past selections, not tonight’s player hit probability. Player L5/L10 results are context; no recent-form gate has been added.')
 with st.expander('Version & move updates · all props',expanded=False):
  st.caption('Dec1 Hot Players: a separate observed-form watchlist across all priced players. Green, confidence, move records and the old log shortlist do not qualify or reject a player on this page. Missing current histories are checked against official NHL logs, without changing the model tracker.')
  st.caption('Dec1 display patch: the old PPP Assist overlap beta is archived after its unchanged-rule replay. Original beta records remain preserved; this does not retire PP V2/V3 moves.')
  st.caption('The new record versions start with the verified combined totals through Dec 12. Inspect preserves the original and Since Check split. Rule dates and research review dates remain separate from grading dates.')
  st.caption('Dec 2: all six prop groups audited through Dec 1. Dec 3: targeted Runic Reprieve II and Stormbreaker’s Wrath reviews through Dec 2; their lead pauses are approved below. Other research recommendations remain for review.')
  st.caption('Dec 3 display patch: Stormbreaker’s Wrath and Runic Reprieve II are paused from recommendation leads and optional badges. Their rules, saved records and research tracking remain intact. Hot Players L5/L10/L20 now sort numerically; exact records remain visible.')
  st.caption('Dec 7 display patch: Astral Ambush II is paused from Goals leads after the goal-drought review through Dec 6. Matching plays still count toward its record, and the move is marked tracking only in Inspect.')
  st.caption('Dec 12 display patch: Blood Frenzy, Power Surge, and Measured Siege are tracking only in Goals Inspect. Matching plays continue to count toward their records.')
  st.caption('Dec 12 Reaper’s Return update: Reaper’s Return is tracking only in Goals Inspect. Its original rule and results continue to be tracked.')
  st.caption('Dec 14 display patch: Moonlit Invocation, Oracle’s Refrain III, Echo Stomp · PP Crossfire, and Iron Vanguard · Last Stand are tracking only in Inspect. The strongest remaining eligible move leads each card.')
  st.caption('Dec 14 lead review: Runic Stillwater, Oracle’s Guidance, Countermarch · I, and Runebinder’s Dominion are tracking only in Inspect. The strongest remaining eligible move leads each card.')
  st.caption('Five Assist fallbacks also lost money both since their original check and Dec 1–13. Staff (Green Stance), Staff of Insight, Runebinder’s Aegis, Runebinder’s Cadence, and Oracle’s Refrain are tracking only in Inspect.')
  st.caption('Dec 16 display patch: Power Channel, Controlled Finish, Counterspell Echo II and Penalty Snare are tracking only in Inspect. War Hammer · PP scoring is research only. Reviewed fallbacks use Echo Stomp · Zone Control, Stormkeeper’s Ascendance or Scout. Measured Might and Runewarden I are still under review.')
  st.caption('Dec 16 V15 display patch: Goals .5 Green 94+ cards flag a drop of 0.10 or more in average expected goals per game over the last five games compared with the previous five. The flag is research context only.')
  st.caption('Dec 16 V16 lead review: Tidebreaker is in Inspect and matching plays continue to count. Exposed Ward and Keeper’s Bane remain eligible and under review.')
  st.caption('Dec 17 V17 lead review: Thunderclap is in Inspect and matching plays continue to count. If it has no eligible replacement, its record is in Scout Board under Inspect.')
  st.caption('Dec 17 V18 lead review: Stonewall II is in Inspect. Matching plays continue to count. Storm Ward and Relentless March are on watch.')
  rows=entries()
  def day(v):
   try:return date.fromisoformat(v).strftime('%b %d').replace(' 0',' ')
   except (ValueError,TypeError):return v
  body=''
  for r in rows:
   detail=f"Reviewed {r['Reviewed version'] or 'version not recorded'} using results through {day(r['Research results through']) or 'not recorded'}. {r['Research scope'] or 'Research review'} This date does not apply recommendations."
   values=[r['Prop'],r['Record version'],day(r['Record checkpoint']),r['Version'],
           day(r['Rules last changed']),day(r['Last research review']),day(r['Graded through']),r['Update']]
   cells=''.join('<td'+(' title="'+escape(detail,quote=True)+'"' if i==5 else '')+'>'+escape(str(value))+'</td>' for i,value in enumerate(values))
   body+='<tr>'+cells+'</tr>'
  st.html('<style>.wv-patch-scroll{max-width:100%;overflow-x:auto}.wv-patch-table{width:100%;min-width:1080px;border-collapse:collapse;font-size:13px;line-height:1.5}.wv-patch-table th,.wv-patch-table td{padding:9px 12px;border-bottom:1px solid #8593a133;text-align:left;vertical-align:top}.wv-patch-table th{font-weight:750;white-space:nowrap}.wv-patch-table td:nth-child(-n+7){white-space:nowrap}.wv-patch-table th:nth-child(2){min-width:55px}</style><div class="wv-patch-scroll"><table class="wv-patch-table"><thead><tr><th>Prop</th><th>Record version</th><th>Record checkpoint</th><th>Rule version</th><th>Rules last changed</th><th>Last research review</th><th>Graded through</th><th>Rule update history</th></tr></thead><tbody>'+body+'</tbody></table></div>')
  st.caption('Combined records continue updating after grading. The rule kits and return periods are available in Inspect.')



