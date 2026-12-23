'use strict'
const el = id => document.getElementById(id)
const studies = JSON.parse(el('studies').textContent)
const names = ['New York taxis', 'Restaurant tips', 'Penguins']
const descriptions = [
  'A yellow taxi and the New York skyline with the Brooklyn Bridge.',
  'A diner bill, coins, coffee and a slice of cherry pie.',
  'Two penguins by the water on an Antarctic shore.'
]
const lessons = [
  'Extra Trees edged out the validation leader on later pickup dates. The difference was about eight seconds per ride.',
  'The fourth trial targeted absolute error directly. It edged out the kernel model on validation and on the final test.',
  'Simple ridge led on validation. The agent’s kernel model did better on the test set.'
]
const findings = [
  'On the longest quarter of validation trips, the agent underestimated travel time by 12.33 minutes on average.',
  'The reviewer suggested optimizing for absolute error. The fourth trial took the validation lead.',
  'A simple linear model edged ahead on validation. The agent’s kernel model beat it by 16.79 g on the test set.'
]
const rivals = ['uncertainty-aware selection','uncertainty-aware selection','baseline-eligible selection']
const root = 'https://github.com/jananthan30/ml-pipeline'
const picture = i => `assets/${studies[i].key}.webp`
const format = (d,n) => d.unit === 'USD' ? '$'+n.toFixed(3) : n.toFixed(2)+' '+d.unit
const sample = d => `${d.rows.train} training, ${d.rows.validation} validation and ${d.rows.test} test examples`
const game = el('game')
let view = 0, round = 0, answers = []

function study(index) {
  view = (index + studies.length) % studies.length
  const d = studies[view]
  el('scene').src = picture(view)
  el('scene').alt = descriptions[view]
  el('dataset').value = String(view)
  el('caption').innerHTML = `<span>Round ${view+1} of 3</span> ${names[view]}`
  const max = Math.max(...d.models.map(m => m.validation))
  el('example').innerHTML = `
    <p class="aside">Average validation error. Lower is better.</p>
    <ol class="trials">${d.models.map(m => `
      <li class="${m.id===d.chosen.id?'chosen':''}"><span>${m.name}</span>
      <i aria-hidden="true" style="--width:${(100*m.validation/max).toFixed(2)}%"></i>
      <b>${format(d,m.validation)}</b></li>`).join('')}</ol>
    <details><summary>See the recorded decision</summary>
      <p>${d.input} ${d.split}</p>
      <p>The v1.0 agent selected <b>${d.chosen.name}</b>. Its average error was <b>${format(d,d.chosen.test)}</b> on ${d.rows.test} unseen examples.</p>
      <p>${findings[view]}</p>
      <h4>Reviewer’s hypothesis before trial four</h4>
      <blockquote>${d.review}</blockquote>
      <p class="aside">${sample(d)}</p>
    </details>`
}
el('prev').onclick = () => study(view-1)
el('forward').onclick = () => study(view+1)
el('dataset').onchange = event => study(Number(event.target.value))
el('run').addEventListener('toggle', () => {
  if (!el('run').open && location.hash === '#run') history.replaceState(null,'',location.pathname+location.search)
})
el('copyCmd').onclick = async event => {
  const btn = event.currentTarget
  try { await navigator.clipboard.writeText(el('cmd').textContent); btn.textContent='Command copied' }
  catch { window.getSelection().selectAllChildren(el('cmd')); btn.textContent='Selected. Copy manually.' }
}
const pair = i => i === 1 ? [studies[i].rival,studies[i].chosen] : [studies[i].chosen,studies[i].rival]
const wins = (d,m) => m.test===Math.min(d.rival.test,d.chosen.test)
const total = agent => answers.filter((m,i) => wins(studies[i],agent?studies[i].chosen:m)).length
function show(content) {
  game.innerHTML = content
  window.scrollTo(0,0)
  const heading = game.querySelector('h1')
  heading.tabIndex = -1
  heading.focus({preventScroll:true})
}
function board(content) {
  const d = studies[round]
  show(`<div class="scoreline">
    <a href="./" id="home">Exit game</a>
    <div class="progress" aria-label="Round ${round+1} of 3">${studies.map((s,i)=>`<span class="${i===round?'now':i<round?'done':''}">${i+1}</span>`).join('')}</div>
    <div class="points">You <b>${total(false)}</b> <span>Agent <b>${total(true)}</b></span></div>
    </div>
    <div class="round">
      <figure><img width="1536" height="1024" src="${picture(round)}" alt="${descriptions[round]}">
      <figcaption>Round ${round+1} of 3 &nbsp; ${names[round]}</figcaption></figure>
      <div class="decision">${content}</div>
    </div>
    <details class="protocol"><summary>About this round</summary><p>${d.input} ${d.split}</p>
    <p>${sample(d)}. These two choices replay the v1.0 study of planned validation versus ${rivals[round]}. Both you and the agent earn one point for choosing the model with the lower average absolute error on the test set.</p></details>`)
}
function question() {
  const d = studies[round]
  board(`<h1>${d.question}</h1>
    <p>${d.input}</p>
    <h3>Which model will do better on new data?</h3>
    <p class="aside">Average error on validation data. Lower is better.</p>
    <div class="choices">${pair(round).map((m,i)=>`<button id="pick${i}" class="pick"><span class="letter">${'AB'[i]}</span><span>${m.name}</span><strong>${format(d,m.validation)}</strong></button>`).join('')}</div>`)
  pair(round).forEach((m,i)=>{ el('pick'+i).onclick = ()=>reveal(m) })
}
function reveal(m) {
  if (answers.length!==round) return
  answers.push(m)
  const d = studies[round], same = m===d.chosen
  const title = wins(d,m) ? (same?'You both got it.':'You beat the agent!') : (same?'You both missed it.':'Point to the agent.')
  board(`<h1>${title}</h1><p>${lessons[round]}</p>
    <h3>Average error on ${d.rows.test} unseen examples</h3>
    <div class="choices">${pair(round).map(p=>`<div class="result ${wins(d,p)?'best':''}">
      <span>${p.name}<small>${p===m?(same?'You and the agent':'Your pick'):p===d.chosen?'Agent’s pick':''}</small></span>
      <strong>${format(d,p.test)}</strong></div>`).join('')}</div>
    <button class="primary" id="next">${round===2?'See my score':'Next round'}</button>`)
  el('next').onclick = ()=>{ round++; if (round===3) finish(); else question() }
}
function start() {
  round=0
  answers=[]
  question()
}
function finish() {
  const y = total(false), a = total(true)
  const url = location.protocol.startsWith('http') ? location.origin+location.pathname+'#play' : 'https://jananthan30.github.io/ml-pipeline/#play'
  const score = `I scored ${y}/3 against ML Pipeline’s ${a}/3 on New York taxis, restaurant tips and penguins. Can you beat the agent? ${url}`
  show(`<div class="finish">
    <div class="triptych">${studies.map((d,i)=>`<img src="${picture(i)}" width="1536" height="1024" alt="">`).join('')}</div>
    <h1>${y>a?'You beat the agent.':y===a?'It’s a tie.':'The agent wins this time.'}</h1>
    <p class="totals">You ${y}/3 &nbsp; &nbsp; Agent ${a}/3</p>
    <table><thead><tr><th>Average test error</th><th>You</th><th>Agent</th></tr></thead>
    <tbody>${studies.map((d,i)=>`<tr><td>${names[i]}</td><td>${format(d,answers[i].test)}</td><td>${format(d,d.chosen.test)}</td></tr>`).join('')}</tbody></table>
    <div class="actions"><button id="copy" class="primary">Copy my score</button><button class="secondary" id="again">Play again</button><a href="${root}">Star on GitHub</a></div>
    <p id="status" role="status"></p><textarea hidden readonly id="manual" aria-label="Score to copy"></textarea>
    <p>Explore a <a href="sample.html">sample report</a> or <a href="./#run">run the sample</a>.</p>
  </div>`)
  el('again').onclick = start
  el('copy').onclick = async () => {
    const msg = el('status'), box = el('manual')
    try { await navigator.clipboard.writeText(score); msg.textContent='Score copied.' }
    catch { box.value=score; box.hidden=false; box.focus(); box.select(); msg.textContent='Your score is selected. Copy it with your usual shortcut.' }
  }
}
function route() {
  const playing = location.hash==='#play'
  el('intro').hidden = playing
  game.hidden = !playing
  if (playing) { start(); return }
  if (location.hash==='#run') {
    el('run').open=true
    el('run').scrollIntoView({block:'start'})
    el('run').querySelector('summary').focus({preventScroll:true})
  } else if (['#install','#codex','#claude','#results'].includes(location.hash)) {
    if (location.hash==='#codex' || location.hash==='#claude') chooseHost(location.hash.slice(1))
    el(location.hash==='#results'?'results':'install').scrollIntoView()
  } else if (location.hash!=='#app') window.scrollTo(0,0)
}
// Keep the browser from scrolling to the start link before switching screens.
el('play').addEventListener('click',event=>{
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
  event.preventDefault()
  history.pushState(null,'','#play')
  route()
})
document.querySelector('.skip').addEventListener('click',event=>{
  event.preventDefault()
  el('app').focus()
})
function chooseHost(host) {
  const claude = host==='claude'
  el('claude').setAttribute('aria-pressed', String(claude))
  el('codex').setAttribute('aria-pressed', String(!claude))
  el('installer').textContent=el('installer').textContent.replace(/(codex|claude)$/,host)
  el('hostName').textContent=claude?'Claude Code':'Codex'
  el('hostNote').innerHTML=(claude
    ? 'Claude Code installed successfully. Live reviews stopped at Gate A because model access was unavailable.'
    : 'Codex completed both real studies.')+' <a href="#results">See the results</a>'
  el('copyInstall').textContent='Copy command'
}
for (const host of ['codex','claude']) el(host).onclick=()=>{
  chooseHost(host)
  history.replaceState(null,'','#'+host)
}
for (const [button,id] of [['copyInstall','installer'],['copyPrompt','prompt']]) {
  el(button).onclick=async()=>{
    try {
      await navigator.clipboard.writeText(el(id).textContent)
      el(button).textContent='Copied ✓'
    } catch {
      window.getSelection().selectAllChildren(el(id))
      el(button).textContent='Selected. Copy manually.'
    }
  }
}
study(0)
route()
window.addEventListener('hashchange',route)
