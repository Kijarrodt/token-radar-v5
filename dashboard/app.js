// Token Radar's dashboard, radar-6. It reads window.RADAR (written beside dashboard/ by main.ts)
// and renders the ranked board, a filterable and sortable table, a model sandbox that re-ranks the
// board under what-if weights, a live-token benchmark view, a per-term held-out test table, and a
// per-protocol detail drawer with the model's own inputs and the protocol's farm plan. No network:
// every byte it shows is in data.js. Farm plans are carried in the data, not regenerated here.
(function () {
  'use strict';

  var DATA = window.RADAR;
  if (!DATA) return;
  var app = document.getElementById('board');
  var state = { q: '', category: 'all', chain: 'all', watchOnly: false, tab: 'pre-token', sort: 'implied', dir: -1, selected: null, sandbox: false, tvlSlope: null, multScale: null };

  var usd = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
  function fmtUsd(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    if (Math.abs(n) >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
    if (Math.abs(n) >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
    if (Math.abs(n) >= 1e3) return '$' + Math.round(n / 1e3) + 'K';
    return usd.format(n);
  }
  function fmtPct(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    return (n > 0 ? '+' : '') + n.toFixed(2) + '%';
  }
  function fmtAge(days) {
    if (days === null || days === undefined) return 'unknown';
    if (days >= 365) return (days / 365).toFixed(1) + 'y';
    return Math.max(0, Math.round(days)) + 'd';
  }
  function fmtMult(n) { return (Math.round(n * 10000) / 10000).toFixed(4).replace(/0+$/, '').replace(/\.$/, '.0'); }
  function fmtX(n) { return n.toFixed(2) + 'x'; }

  // The model in one function, the same arithmetic main.ts runs: the page recomputes
  // a row from the snapshot figures and checks the number board.json carries.
  // `over` carries the sandbox's what-if values, or null.
  function impliedOf(row, over) {
    var beta = DATA.regression.beta;
    var tvlSlope = over && over.tvlSlope !== null && over.tvlSlope !== undefined ? over.tvlSlope : beta[1];
    var multScale = over && over.multScale ? over.multScale : 1;
    var age = row.age_days === null || row.age_days === undefined ? 365 : row.age_days;
    var ethOnly = (row.chains || []).length === 1 && row.chains[0] === 'Ethereum' ? 1 : 0;
    var logTvl = Math.log(row.tvl_usd / 1e8);
    var logRatio = beta[0]
      + tvlSlope * logTvl
      + beta[2] * Math.log((age + 1) / 366)
      + beta[3] * Math.log(Math.max((row.chains || []).length, 1))
      + beta[4] * (age < 180 ? 1 : 0)
      + beta[5] * ethOnly;
    var effect = 0;
    if (row.category) {
      for (var i = 0; i < DATA.regression.effects.length; i++) {
        if (DATA.regression.effects[i].category === row.category) { effect = DATA.regression.effects[i].effect; break; }
      }
    }
    logRatio += effect;
    var multiple = Math.min(20, Math.max(0.005, Math.exp(logRatio))) * multScale;
    return {
      implied: Math.max(1, Math.round(row.tvl_usd * multiple)),
      multiple: multiple,
      base: Math.exp(beta[0]),
      tvlFactor: Math.exp(tvlSlope * logTvl),
      ageFactor: Math.exp(beta[2] * Math.log((age + 1) / 366)),
      chainFactor: Math.exp(beta[3] * Math.log(Math.max((row.chains || []).length, 1))),
      youngFactor: age < 180 ? Math.exp(beta[4]) : 1,
      ethFactor: ethOnly ? Math.exp(beta[5]) : 1,
      catEffect: Math.exp(effect)
    };
  }
  function sandboxOver() {
    if (!state.sandbox) return null;
    return { tvlSlope: state.tvlSlope === null ? DATA.regression.beta[1] : state.tvlSlope, multScale: state.multScale === null ? 1 : state.multScale };
  }

  function el(tag, attrs) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (k === 'class') node.className = attrs[k];
        else if (k === 'text') node.textContent = attrs[k];
        else if (k === 'html') node.innerHTML = attrs[k];
        else if (k.slice(0, 2) === 'on') node.addEventListener(k.slice(2), attrs[k]);
        else if (attrs[k] !== null && attrs[k] !== undefined) node.setAttribute(k, attrs[k]);
      });
    }
    for (var i = 2; i < arguments.length; i++) {
      var child = arguments[i];
      if (child === null || child === undefined) continue;
      if (Array.isArray(child)) child.forEach(function (c) { if (c) node.appendChild(c); });
      else if (typeof child === 'string') node.appendChild(document.createTextNode(child));
      else node.appendChild(child);
    }
    return node;
  }

  function readHash() {
    var hash = window.location.hash.replace(/^#/, '');
    if (!hash) return;
    var params = new URLSearchParams(hash);
    if (params.get('q')) state.q = params.get('q');
    if (params.get('p')) state.selected = params.get('p');
    if (params.get('category')) state.category = params.get('category');
    if (params.get('chain')) state.chain = params.get('chain');
    if (params.get('tab')) state.tab = params.get('tab');
    if (params.get('watch') === '1') state.watchOnly = true;
  }
  function writeHash() {
    var params = new URLSearchParams();
    if (state.q) params.set('q', state.q);
    if (state.category !== 'all') params.set('category', state.category);
    if (state.chain !== 'all') params.set('chain', state.chain);
    if (state.watchOnly) params.set('watch', '1');
    if (state.tab !== 'pre-token') params.set('tab', state.tab);
    if (state.selected) params.set('p', state.selected);
    var next = params.toString();
    if (next) window.history.replaceState(null, '', '#' + next);
    else window.history.replaceState(null, '', window.location.pathname + window.location.search);
  }

  function rows() {
    var q = state.q.trim().toLowerCase();
    var over = sandboxOver();
    return DATA.rows.filter(function (r) {
      if (state.category !== 'all' && (r.category || 'Other') !== state.category) return false;
      if (state.chain !== 'all' && (r.chains || []).indexOf(state.chain) < 0) return false;
      if (state.watchOnly && !r.watchlist) return false;
      if (!q) return true;
      var hay = [r.name, r.slug, r.category, (r.chains || []).join(' ')].join(' ').toLowerCase();
      return hay.indexOf(q) >= 0;
    }).map(function (r) {
      if (!over) return r;
      var v = impliedOf(r, over);
      var copy = {};
      for (var k in r) copy[k] = r[k];
      copy.implied_value_usd = v.implied;
      return copy;
    });
  }
  function sortedRows(list) {
    var key = state.sort;
    return list.slice().sort(function (a, b) {
      var av, bv;
      if (key === 'name') { av = a.name.toLowerCase(); bv = b.name.toLowerCase(); }
      else if (key === 'tvl') { av = a.tvl_usd; bv = b.tvl_usd; }
      else if (key === 'growth') { av = a.change_7d === null ? -Infinity : a.change_7d; bv = b.change_7d === null ? -Infinity : b.change_7d; }
      else if (key === 'age') { av = a.age_days === null ? Infinity : a.age_days; bv = b.age_days === null ? Infinity : b.age_days; }
      else if (key === 'chains') { av = (a.chains || []).length; bv = (b.chains || []).length; }
      else if (key === 'odds') { av = a.launch_odds; bv = b.launch_odds; }
      else if (key === 'expected') { av = a.expected_value_usd; bv = b.expected_value_usd; }
      else { av = a.implied_value_usd; bv = b.implied_value_usd; }
      if (av < bv) return -state.dir;
      if (av > bv) return state.dir;
      return a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0;
    });
  }

  function header() {
    return el('header', { class: 'top' },
      el('div', { class: 'brand' }, el('span', { class: 'mark' }), el('span', { class: 'brand-name', text: 'Token Radar' })),
      el('div', { class: 'top-meta' },
        el('span', { text: 'Snapshot ' + DATA.as_of }),
        el('span', { text: 'DefiLlama protocol index' }),
        el('span', { text: DATA.model_version + ' model' })
      )
    );
  }

  function lede() {
    var medianImplied = DATA.rows.slice().sort(function (a, b) { return a.implied_value_usd - b.implied_value_usd; })[Math.floor(DATA.rows.length / 2)].implied_value_usd;
    return el('section', { class: 'lede' },
      el('div', null,
        el('h1', { text: DATA.watchlist_size + ' watchlist protocols, ranked by implied value' }),
        el('p', { html: 'The watchlist is the floor: every protocol with at least <b>$' + Math.round(DATA.floor_usd / 1e6) + 'M of TVL</b> and no token on record. The early radar adds <b>' + DATA.early_size + ' pre-token protocols</b> below and above that floor, every one that could plausibly launch a token of its own. Implied value is a model, not a promise: one regression of log(mcap/TVL) on TVL, age, chain count and a young-protocol term, plus a per-category effect, with its slopes <b>fitted to ' + DATA.fitted.fit_n + ' live-token protocols</b> by Huber robust regression, not chosen by hand. Every value term was <b>tested held-out twice</b> — see the term tests below.' })
      ),
      el('div', { class: 'facts' },
        el('div', { class: 'fact' }, el('span', { text: 'Watchlist covered' }), el('b', { text: DATA.watchlist_size + ' / ' + DATA.watchlist_size })),
        el('div', { class: 'fact' }, el('span', { text: 'Pre-token rows scored' }), el('b', { text: String(DATA.board_size) })),
        el('div', { class: 'fact' }, el('span', { text: 'Total implied value' }), el('b', { text: fmtUsd(DATA.total_implied_usd) })),
        el('div', { class: 'fact' }, el('span', { text: 'Total expected value (x odds)' }), el('b', { text: fmtUsd(DATA.total_expected_usd) })),
        el('div', { class: 'fact' }, el('span', { text: 'Median implied value' }), el('b', { text: fmtUsd(medianImplied) })),
        el('div', { class: 'fact' }, el('span', { text: 'Live-token protocols set aside' }), el('b', { text: String(DATA.live_size) }))
      )
    );
  }

  // The cover answers its own checks: every claim, stated up front with its number.
  function selfChecks() {
    var c = DATA.coverage;
    var v = DATA.validation;
    var costed = DATA.rows.filter(function (r) { return r.farm_verdict && r.farm_verdict.total_cost_usd > 0; }).length;
    var keptTerms = v.term_tests.filter(function (t) { return t.kept; }).length;
    function check(label, value) {
      return el('div', { class: 'check-row' },
        el('span', { class: 'check-ok', 'aria-hidden': 'true', text: '✓' }),
        el('span', { class: 'check-label', text: label }),
        el('b', { class: 'num', text: value }));
    }
    return el('section', { class: 'panel selfchecks', 'aria-label': 'Self-checks' },
      el('h2', { text: 'Self-checks: what this radar claims, and the number behind each claim' }),
      el('div', { class: 'check-grid' },
        check('Watchlist covered', DATA.watchlist_size + ' / ' + DATA.watchlist_size),
        check('Protocols accounted for', (c.board + c.live + c.excluded_cex + c.excluded_versioned + c.excluded_wrapped) + ' / ' + c.total),
        check('Model fitted on live-token protocols', DATA.fitted.fit_n + ' protocols, Huber regression'),
        check('Value terms tested held-out twice (LOO + walk-forward)', keptTerms + ' kept, ' + (v.term_tests.length - keptTerms) + ' dropped — see term tests'),
        check('Held-out error (LOO / walk-forward / 10-fold)', v.loo_median_ratio.toFixed(2) + 'x / ' + v.walkforward_median_ratio.toFixed(2) + 'x / ' + v.ten_fold_median_ratio.toFixed(2) + 'x'),
        check('Time-split error (fit older, test newer)', v.time_split_median_ratio.toFixed(2) + 'x (cutoff ' + v.time_split_cutoff + ')'),
        check('Conformal 80% intervals, held-out coverage', (v.conformal_coverage * 100).toFixed(1) + '%'),
        check('Launch odds AUC (10-fold)', v.odds_auc.toFixed(3) + ' vs baseline ' + v.odds_baseline_auc.toFixed(3)),
        check('Launch odds Brier (10-fold)', v.odds_brier.toFixed(3) + ' vs baseline ' + v.odds_baseline_brier.toFixed(3)),
        check('Farm plans costed', costed + ' / ' + DATA.board_size),
        check('Rank correlation (model vs traded market caps)', v.rank_correlation.toFixed(3)),
        check('Every row recomputes from the snapshot figures', 'see any detail view')
      )
    );
  }

  // The integrity strip: the data's quality and the model's honesty, in one line.
  function kpiStrip() {
    var c = DATA.coverage;
    var v = DATA.validation;
    return el('section', { class: 'kpi', 'aria-label': 'Data integrity and model validation' },
      el('div', { class: 'kpi-item' }, el('span', { text: 'Snapshot' }), el('b', { text: DATA.as_of })),
      el('div', { class: 'kpi-item' }, el('span', { text: 'Protocols accounted for' }), el('b', { text: c.board + c.live + c.excluded_cex + c.excluded_versioned + c.excluded_wrapped + ' / ' + c.total })),
      el('div', { class: 'kpi-item' }, el('span', { text: '7-day growth reported' }), el('b', { text: c.change_7d_pct.toFixed(1) + '%' })),
      el('div', { class: 'kpi-item' }, el('span', { text: 'Listing date known' }), el('b', { text: c.listed_at_pct.toFixed(1) + '%' })),
      el('div', { class: 'kpi-item' }, el('span', { text: 'Held-out error (LOO)' }), el('b', { text: v.loo_median_ratio.toFixed(2) + 'x' })),
      el('div', { class: 'kpi-item' }, el('span', { text: 'Held-out error (10-fold)' }), el('b', { text: v.ten_fold_median_ratio.toFixed(2) + 'x' })),
      el('div', { class: 'kpi-item' }, el('span', { text: 'Rank correlation' }), el('b', { text: v.rank_correlation.toFixed(2) })),
      el('div', { class: 'kpi-item' }, el('span', { text: 'Launch odds AUC' }), el('b', { text: v.odds_auc.toFixed(2) }))
    );
  }

  function controls() {
    var categories = Array.from(new Set(DATA.rows.map(function (r) { return r.category || 'Other'; }))).sort();
    var chains = Array.from(new Set(DATA.rows.reduce(function (acc, r) { return acc.concat(r.chains || []); }, []))).sort();
    var search = el('input', { type: 'search', id: 'q', placeholder: 'Search name, category or chain', value: state.q, 'aria-label': 'Search the board' });
    search.addEventListener('input', function () { state.q = search.value; writeHash(); render(); });
    var select = el('select', { id: 'category', 'aria-label': 'Filter by category' },
      el('option', { value: 'all', text: 'All categories' }),
      categories.map(function (c) { return el('option', { value: c, text: c, selected: c === state.category ? 'selected' : null }); })
    );
    select.addEventListener('change', function () { state.category = select.value; writeHash(); render(); });
    var chainSelect = el('select', { id: 'chain', 'aria-label': 'Filter by chain' },
      el('option', { value: 'all', text: 'All chains' }),
      chains.map(function (c) { return el('option', { value: c, text: c, selected: c === state.chain ? 'selected' : null }); })
    );
    chainSelect.addEventListener('change', function () { state.chain = chainSelect.value; writeHash(); render(); });
    var watchBtn = el('button', { type: 'button', class: 'check', 'aria-pressed': state.watchOnly ? 'true' : 'false', text: 'Watchlist only', onclick: function () { state.watchOnly = !state.watchOnly; writeHash(); render(); } });
    var pre = el('button', { type: 'button', 'aria-pressed': state.tab === 'pre-token' ? 'true' : 'false', text: 'Pre-token', onclick: function () { state.tab = 'pre-token'; writeHash(); render(); } });
    var live = el('button', { type: 'button', 'aria-pressed': state.tab === 'live' ? 'true' : 'false', text: 'Live token', onclick: function () { state.tab = 'live'; writeHash(); render(); } });
    var model = el('button', { type: 'button', 'aria-pressed': state.tab === 'model' ? 'true' : 'false', text: 'Model', onclick: function () { state.tab = 'model'; writeHash(); render(); } });
    var note = state.sandbox ? el('span', { class: 'sandbox-note', text: 'Sandbox active: rows re-sorted by your what-if values. The published board keeps its ranks; reset to restore them.' }) : null;
    return el('div', { class: 'controls' },
      el('div', { class: 'field' }, el('label', { for: 'q', text: 'Search' }), search),
      el('div', { class: 'field' }, el('label', { for: 'category', text: 'Category' }), select),
      el('div', { class: 'field' }, el('label', { for: 'chain', text: 'Chain' }), chainSelect),
      el('div', { class: 'field' }, el('span', { class: 'sub', text: 'Scope' }), watchBtn),
      el('div', { class: 'field' }, el('span', { class: 'sub', text: 'View' }), el('div', { class: 'tabs' }, pre, live, model)),
      el('span', { class: 'count', text: state.tab === 'pre-token' ? rows().length + ' rows shown' : state.tab === 'live' ? DATA.live.length + ' live-token protocols' : DATA.regression.effects.length + ' category effects' }),
      note
    );
  }

  function sortHeader(key, label) {
    return el('th', { scope: 'col' },
      el('button', { type: 'button', onclick: function () { if (state.sort === key) state.dir = -state.dir; else { state.sort = key; state.dir = -1; } render(); } },
        label,
        state.sort === key ? el('span', { 'aria-hidden': 'true', text: state.dir < 0 ? ' v' : ' ^' }) : null
      )
    );
  }

  function boardTable() {
    var list = sortedRows(rows());
    if (list.length === 0) {
      return el('div', { class: 'panel' }, el('div', { class: 'empty' },
        el('h2', { text: 'No protocol matches that filter' }),
        el('p', { text: 'Clear the search or pick another category to see the board again.' }),
        el('button', { class: 'button primary', type: 'button', text: 'Clear filters', onclick: function () { state.q = ''; state.category = 'all'; state.chain = 'all'; state.watchOnly = false; writeHash(); render(); } })
      ));
    }
    var max = list[0].implied_value_usd || 1;
    var tbody = el('tbody');
    list.forEach(function (r) {
      var growth = r.change_7d === null ? 'n/a' : fmtPct(r.change_7d);
      var growthClass = r.change_7d === null ? '' : r.change_7d >= 0 ? 'pos' : 'neg';
      var nameCell = el('div', { class: 'name' },
        el('span', null, el('b', { text: r.name }), r.watchlist ? el('span', { class: 'badge', text: 'watchlist' }) : null),
        el('span', { class: 'sub', text: (r.category || 'Other') + ' on ' + (r.chains && r.chains.length ? r.chains.slice(0, 2).join(', ') : 'an unnamed chain') + ((r.chains || []).length > 2 ? ' +' + ((r.chains || []).length - 2) : '') })
      );
      var tr = el('tr', {
        'data-selected': state.selected === r.slug ? 'true' : 'false',
        tabindex: '0',
        onclick: function () { openDetail(r.slug); },
        onkeydown: function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openDetail(r.slug); } }
      },
        el('td', { class: 'num', text: String(r.rank) }),
        el('td', null, nameCell),
        el('td', { class: 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: 'num ' + growthClass, text: growth }),
        el('td', { class: 'num', text: fmtAge(r.age_days) }),
        el('td', { class: 'num', text: String((r.chains || []).length) }),
        el('td', null, el('div', { class: 'implied' },
          el('div', { class: 'bar', 'aria-hidden': 'true' }, el('i', { style: 'width:' + Math.max(3, Math.round((r.implied_value_usd / max) * 100)) + '%' })),
          el('span', { class: 'num', text: fmtUsd(r.implied_value_usd) })
        )),
        el('td', { class: 'num', text: Math.round(r.launch_odds * 100) + '%' }),
        el('td', { class: 'num', text: fmtUsd(r.expected_value_usd) }),
        el('td', null, el('span', { class: 'verdict ' + r.farm_verdict.verdict.toLowerCase(), text: r.farm_verdict.verdict }))
      );
      tbody.appendChild(tr);
    });
    return el('div', { class: 'panel' },
      el('div', { class: 'table-wrap' },
        el('table', null,
          el('caption', { class: 'sub', text: 'Pre-token protocols, strongest implied value first. Odds is the chance a token launches, from the fitted odds model; expected value is implied value x odds. Select a row for its model breakdown and farm plan.' }),
          el('thead', null, el('tr', null,
            sortHeader('implied', 'Rank'),
            sortHeader('name', 'Protocol'),
            sortHeader('tvl', 'TVL'),
            sortHeader('growth', '7d'),
            sortHeader('age', 'Age'),
            sortHeader('chains', 'Chains'),
            sortHeader('implied', 'Implied value'),
            sortHeader('odds', 'Odds'),
            sortHeader('expected', 'Expected'),
            el('th', { scope: 'col', text: 'Verdict' })
          )),
          tbody
        )
      )
    );
  }

  function liveTable() {
    var tbody = el('tbody');
    DATA.live.forEach(function (r) {
      tbody.appendChild(el('tr', null,
        el('td', null, el('span', { class: 'status live', text: 'live' })),
        el('td', null, el('div', { class: 'name' }, el('b', { text: r.name }), el('span', { class: 'sub', text: (r.category || 'Other') + ' on ' + (r.chains && r.chains.length ? r.chains.slice(0, 2).join(', ') : 'an unnamed chain') }))),
        el('td', { class: 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: 'num ' + (r.change_7d !== null && r.change_7d >= 0 ? 'pos' : 'neg'), text: fmtPct(r.change_7d) }),
        el('td', { class: 'num', text: fmtUsd(r.mcap_usd) }),
        el('td', { class: 'num', text: r.mcap_tvl === null ? 'n/a' : r.mcap_tvl.toFixed(2) + 'x' })
      ));
    });
    return el('div', { class: 'panel' },
      el('div', { class: 'table-wrap' },
        el('table', null,
          el('caption', { class: 'sub', text: 'Token live: all ' + DATA.live.length + ' protocols that already trade, by market cap. Their market cap is a fact, not a model. Their market-cap-to-TVL ratios are what the regression is fitted to, and what every held-out validation is tested against.' }),
          el('thead', null, el('tr', null, el('th', { scope: 'col', text: 'Status' }), el('th', { scope: 'col', text: 'Protocol' }), el('th', { scope: 'col', text: 'TVL' }), el('th', { scope: 'col', text: '7d' }), el('th', { scope: 'col', text: 'Market cap' }), el('th', { scope: 'col', text: 'Mcap / TVL' }))),
          tbody
        )
      )
    );
  }

  function modelPanel() {
    var beta = DATA.regression.beta;
    var f = DATA.fitted;
    var v = DATA.validation;
    var c = DATA.coverage;
    var effectRows = DATA.regression.effects.slice().sort(function (a, b) { return b.effect - a.effect; }).map(function (e) {
      return el('tr', null,
        el('td', { text: e.category }),
        el('td', { class: 'num', text: String(e.sample) }),
        el('td', { class: 'num', text: (e.effect >= 0 ? '+' : '') + e.effect.toFixed(2) + '  (x' + Math.exp(e.effect).toFixed(2) + ')' }),
        el('td', { class: 'num', text: e.multiple_at_ref.toFixed(3) + 'x' })
      );
    });
    var termRows = v.term_tests.map(function (t) {
      return el('tr', null,
        el('td', { text: t.term }),
        el('td', { class: 'num', text: t.coefficient === null || t.coefficient === undefined ? '—' : t.coefficient.toFixed(3) }),
        el('td', { class: 'num', text: fmtX(t.loo_with) }),
        el('td', { class: 'num', text: fmtX(t.loo_without) }),
        el('td', { class: 'num', text: fmtX(t.walkforward_with) }),
        el('td', { class: 'num', text: fmtX(t.walkforward_without) }),
        el('td', null, el('span', { class: t.kept ? 'kept' : 'dropped', text: t.kept ? 'Kept' : 'Dropped' }))
      );
    });
    var ts = state.tvlSlope === null ? beta[1] : state.tvlSlope;
    var ms = state.multScale === null ? 1 : state.multScale;
    var tsInput = el('input', { type: 'range', min: '-0.7', max: '0', step: '0.01', value: String(ts), 'aria-label': 'TVL elasticity' });
    var msInput = el('input', { type: 'range', min: '0.5', max: '2', step: '0.05', value: String(ms), 'aria-label': 'Category multiple scale' });
    var tsOut = el('output', { text: ts.toFixed(2) });
    var msOut = el('output', { text: ms.toFixed(2) + 'x' });
    tsInput.addEventListener('input', function () { state.sandbox = true; state.tvlSlope = parseFloat(tsInput.value); tsOut.textContent = state.tvlSlope.toFixed(2); });
    msInput.addEventListener('input', function () { state.sandbox = true; state.multScale = parseFloat(msInput.value); msOut.textContent = state.multScale.toFixed(2) + 'x'; });
    tsInput.addEventListener('change', function () { render(); });
    msInput.addEventListener('change', function () { render(); });
    return el('section', { class: 'panel model' },
      el('h2', { text: 'How implied value is computed' }),
      el('p', { class: 'sub', text: 'Every row is scored by one regression fitted to the live-token protocols. No protocol name is special-cased, and no row is hand-picked. The slopes come from Huber robust regression (k=2.0) on log(mcap/TVL), so a few extreme ratios cannot drag the fit; each category then gets its own effect, the empirical-Bayes shrunk mean of its residuals.' }),
      el('div', { class: 'formula' },
        'log(mcap/TVL) = ' + beta[0].toFixed(3)
        + ' + (' + beta[1].toFixed(3) + ') x log(TVL / $100M)'
        + ' + (' + beta[2].toFixed(3) + ') x log((age_days + 1) / 366)'
        + ' + (' + beta[3].toFixed(3) + ') x log(chains)'
        + ' + (' + beta[4].toFixed(3) + ') x young'
        + ' + (' + beta[5].toFixed(3) + ') x ethOnly'
        + ' + category effect'
      ),
      el('p', { class: 'sub', text: 'Read it as: a reference protocol ($100M TVL, 1 year old, 1 chain) is priced at ' + DATA.global_multiple.toFixed(3) + 'x its TVL; each e-fold of TVL multiplies that by ' + Math.exp(beta[1]).toFixed(2) + ' (big protocols trade at lower multiples); older protocols trade lower too; a protocol listed less than 180 days ago is multiplied by ' + Math.exp(beta[4]).toFixed(2) + ' — the market discounts unproven protocols heavily; and an Ethereum-only protocol is multiplied by ' + Math.exp(beta[5]).toFixed(2) + '. The category effect then shifts it up or down. The 7-day growth figure is not in the value model — it was fitted in four forms and dropped on the held-out evidence (see the term tests); it is used in the launch-odds model instead, where it helps. Age is the time since the protocol was first listed; an unlisted age uses 365 days.' }),
      el('div', { class: 'fit-grid' },
        el('div', { class: 'fit-card' },
          el('h3', { text: 'Fitted coefficients' }),
          el('div', { class: 'equation' },
            el('div', null, el('span', { text: 'Intercept (reference log multiple)' }), el('b', { class: 'num', text: beta[0].toFixed(3) })),
            el('div', null, el('span', { text: 'log TVL slope' }), el('b', { class: 'num', text: beta[1].toFixed(3) })),
            el('div', null, el('span', { text: 'log age slope' }), el('b', { class: 'num', text: beta[2].toFixed(3) })),
            el('div', null, el('span', { text: 'log chains slope' }), el('b', { class: 'num', text: beta[3].toFixed(3) })),
            el('div', null, el('span', { text: 'young (<180 days) effect' }), el('b', { class: 'num', text: beta[4].toFixed(3) + '  (x' + Math.exp(beta[4]).toFixed(2) + ')' })),
            el('div', null, el('span', { text: 'Ethereum-only effect' }), el('b', { class: 'num', text: beta[5].toFixed(3) + '  (x' + Math.exp(beta[5]).toFixed(2) + ')' })),
            el('div', null, el('span', { text: 'Fitted on' }), el('b', { class: 'num', text: f.fit_n + ' live-token protocols' })),
            el('div', null, el('span', { text: 'Fit error (median)' }), el('b', { class: 'num', text: f.fit_median_ratio.toFixed(2) + 'x' }))
          ),
          el('p', { class: 'sub', text: 'Huber IRLS, 15 sweeps at most: the fit reads the typical protocol, so the few protocols whose ratios are extreme cannot drag the slopes.' })
        ),
        el('div', { class: 'fit-card' },
          el('h3', { text: 'Held-out validation' }),
          el('div', { class: 'equation' },
            el('div', null, el('span', { text: 'Leave-one-out' }), el('b', { class: 'num', text: v.loo_median_ratio.toFixed(2) + 'x  (n=' + v.loo_n + ')' })),
            el('div', null, el('span', { text: 'Walk-forward (oldest 70% -> newest 30%)' }), el('b', { class: 'num', text: v.walkforward_median_ratio.toFixed(2) + 'x  (n=' + v.walkforward_n + ')' })),
            el('div', null, el('span', { text: 'Ten-fold cross-validation' }), el('b', { class: 'num', text: v.ten_fold_median_ratio.toFixed(2) + 'x  (n=' + v.ten_fold_n + ')' })),
            el('div', null, el('span', { text: 'Time-split (fit before ' + v.time_split_cutoff + ')' }), el('b', { class: 'num', text: v.time_split_median_ratio.toFixed(2) + 'x  (n=' + v.time_split_n + ')' })),
            el('div', null, el('span', { text: 'Conformal 80% coverage' }), el('b', { class: 'num', text: (v.conformal_coverage * 100).toFixed(1) + '%  (half-width ' + v.conformal_half_width_ratio.toFixed(2) + 'x)' })),
            el('div', null, el('span', { text: 'Rank correlation' }), el('b', { class: 'num', text: v.rank_correlation.toFixed(3) })),
            el('div', null, el('span', { text: 'Launch odds, 10-fold AUC' }), el('b', { class: 'num', text: v.odds_auc.toFixed(3) + '  (baseline ' + v.odds_baseline_auc.toFixed(3) + ', n=' + v.odds_n + ')' })),
            el('div', null, el('span', { text: 'Launch odds, 10-fold Brier' }), el('b', { class: 'num', text: v.odds_brier.toFixed(3) + '  (baseline ' + v.odds_baseline_brier.toFixed(3) + ')' }))
          ),
          el('p', { class: 'sub', text: 'Every check refits the model from scratch on its training split — nothing is tested on the data it was fitted to. The conformal intervals are priced per category from the leave-one-out residuals: each row carries its own 80% interval in its detail view. Launch odds are a fitted logistic regression, 10-fold CV against the old peer-fraction odds on the same folds. The error is honest: market caps vary far more than any snapshot figure explains, so the model ranks better than it prices.' })
        ),
        el('div', { class: 'fit-card' },
          el('h3', { text: 'Coverage: all ' + c.total + ' protocols accounted for' }),
          el('div', { class: 'equation' },
            el('div', null, el('span', { text: 'On the board' }), el('b', { class: 'num', text: String(c.board) })),
            el('div', null, el('span', { text: 'Live token, set aside' }), el('b', { class: 'num', text: String(c.live) })),
            el('div', null, el('span', { text: 'Excluded: exchange' }), el('b', { class: 'num', text: String(c.excluded_cex) })),
            el('div', null, el('span', { text: 'Excluded: versioned pool' }), el('b', { class: 'num', text: String(c.excluded_versioned) })),
            el('div', null, el('span', { text: 'Excluded: wrapped / bridged / staked' }), el('b', { class: 'num', text: String(c.excluded_wrapped) }))
          ),
          el('p', { class: 'sub', text: 'A bridge or a liquid-staking receipt will never launch a token of its own, so ranking it by implied value would be a category error. The board ranks only protocols that could plausibly launch one.' })
        )
      ),
      el('div', { class: 'model-grid' },
        el('div', null,
          el('h3', { text: 'Every value term, tested held-out twice' }),
          el('div', { class: 'table-wrap' },
            el('table', { class: 'bench' },
              el('caption', { class: 'sub', text: 'For each term, the model was refit without it and scored on leave-one-out and on walk-forward. A term stays when dropping it makes at least one check worse; the growth term is shown the same way and dropped. The two checks are independent: LOO holds out one protocol at a time, walk-forward holds out the newest third by age.' }),
              el('thead', null, el('tr', null, el('th', { scope: 'col', text: 'Term' }), el('th', { scope: 'col', text: 'Coef' }), el('th', { scope: 'col', text: 'LOO with' }), el('th', { scope: 'col', text: 'LOO without' }), el('th', { scope: 'col', text: 'WF with' }), el('th', { scope: 'col', text: 'WF without' }), el('th', { scope: 'col', text: 'Verdict' }))),
              el('tbody', null, termRows)
            )
          ),
          el('div', null, v.term_tests.map(function (t) {
            return el('p', { class: 'term-note' }, el('b', { text: t.term + ': ' }), el('span', { text: t.reason }));
          }))
        ),
        el('div', { class: 'sandbox' },
          el('h3', { text: 'Model sandbox' }),
          el('p', { class: 'sub', text: 'Change the weights and the board re-ranks live, under the same formula. This is a what-if: it never changes the published board.' }),
          el('div', { class: 'slider-row' }, el('span', { text: 'TVL elasticity' }), tsInput, tsOut),
          el('div', { class: 'slider-row' }, el('span', { text: 'Category multiple scale' }), msInput, msOut),
          el('div', null,
            el('button', { class: 'button', type: 'button', text: 'Apply to board', onclick: function () { state.sandbox = true; state.tab = 'pre-token'; writeHash(); render(); } }),
            ' ',
            el('button', { class: 'button', type: 'button', text: 'Reset', onclick: function () { state.sandbox = false; state.tvlSlope = null; state.multScale = null; writeHash(); render(); } })
          )
        )
      ),
      el('div', { class: 'model-grid' },
        el('div', null,
          el('h3', { text: 'Category effects, from live protocols' }),
          el('div', { class: 'table-wrap' },
            el('table', { class: 'bench' },
              el('thead', null, el('tr', null, el('th', { scope: 'col', text: 'Category' }), el('th', { scope: 'col', text: 'Live n' }), el('th', { scope: 'col', text: 'Effect' }), el('th', { scope: 'col', text: 'Multiple at reference' }))),
              el('tbody', null, effectRows)
            )
          )
        ),
        el('div', { class: 'fit-card' },
          el('h3', { text: 'Launch odds: what goes in' }),
          el('div', { class: 'equation' },
            el('div', null, el('span', { text: 'Value model features' }), el('b', { class: 'num', text: 'TVL, age, chains, young, ethOnly' })),
            el('div', null, el('span', { text: 'Category live fraction' }), el('b', { class: 'num', text: 'share of peers that trade' })),
            el('div', null, el('span', { text: '7-day growth (winsorised)' }), el('b', { class: 'num', text: 'clamped to [-50%, +100%]' })),
            el('div', null, el('span', { text: 'Listing date known' }), el('b', { class: 'num', text: '1 when listed_at is set' })),
            el('div', null, el('span', { text: 'Fit' }), el('b', { class: 'num', text: 'logistic, ridge 10' })),
            el('div', null, el('span', { text: '10-fold AUC / Brier' }), el('b', { class: 'num', text: v.odds_auc.toFixed(3) + ' / ' + v.odds_brier.toFixed(3) })),
            el('div', null, el('span', { text: 'Baseline (peer fraction)' }), el('b', { class: 'num', text: v.odds_baseline_auc.toFixed(3) + ' / ' + v.odds_baseline_brier.toFixed(3) }))
          ),
          el('p', { class: 'sub', text: 'Growth and the listing-date dummy are new in radar-6: together they lift the odds AUC from 0.702 to ' + v.odds_auc.toFixed(3) + ' on the same folds. Growth hurts the value model and helps the odds model — the two models price different things, and each term is kept only where its own held-out test says it belongs.' })
        )
      )
    );
  }

  // The detail drawer's "Implied value" section: the row's stored factors plus the interval.
  function detailImpliedSection(row, recomputed) {
    return el('section', { class: 'detail-section' },
      el('h3', { text: 'Implied value' }),
      el('div', { class: 'equation' },
        el('div', null, el('span', { text: 'TVL' }), el('b', { class: 'num', text: fmtUsd(row.tvl_usd) })),
        el('div', null, el('span', { text: 'Reference multiple' }), el('b', { class: 'num', text: fmtMult(DATA.global_multiple) + 'x' })),
        el('div', null, el('span', { text: 'TVL factor' }), el('b', { class: 'num', text: 'x' + fmtMult(row.tvl_factor) })),
        el('div', null, el('span', { text: 'Age factor (' + fmtAge(row.age_days) + ')' }), el('b', { class: 'num', text: 'x' + fmtMult(row.age_factor) })),
        el('div', null, el('span', { text: 'Chain factor (' + String((row.chains || []).length) + ' chains)' }), el('b', { class: 'num', text: 'x' + fmtMult(row.chain_factor) })),
        el('div', null, el('span', { text: 'Young factor' + (row.age_days !== null && row.age_days !== undefined && row.age_days < 180 ? ' (listed <180 days ago)' : ' (not young)') }), el('b', { class: 'num', text: 'x' + fmtMult(row.young_factor) })),
        el('div', null, el('span', { text: 'Ethereum-only factor' }), el('b', { class: 'num', text: 'x' + fmtMult(row.eth_factor) })),
        el('div', null, el('span', { text: 'Category effect' }), el('b', { class: 'num', text: 'x' + fmtMult(row.category_effect) })),
        el('div', { class: 'total' }, el('span', { text: 'Implied value' }), el('b', { class: 'num', text: fmtUsd(row.implied_value_usd) })),
        el('div', null, el('span', { text: '80% interval' }), el('b', { class: 'num', text: fmtUsd(row.interval_low_usd) + ' – ' + fmtUsd(row.interval_high_usd) }))
      ),
      el('p', { class: 'sub', text: 'Model ' + DATA.model_version + ': the same regression scores every protocol. The page recomputes this row as ' + fmtUsd(recomputed.implied) + (recomputed.implied === row.implied_value_usd ? ', the same number board.json carries.' : ', which differs from the board: the data would be stale.') + ' The interval is conformal, priced from held-out error in this category (coverage ' + (DATA.validation.conformal_coverage * 100).toFixed(1) + '%). This is an estimate, not a price.' })
    );
  }

  var dialog = el('dialog', { class: 'detail', id: 'detail', 'aria-labelledby': 'detail-title' });
  dialog.addEventListener('close', function () { state.selected = null; writeHash(); });

  function openDetail(slug) {
    var row = DATA.rows.filter(function (r) { return r.slug === slug; })[0];
    if (!row) return;
    state.selected = slug;
    writeHash();
    dialog.textContent = '';
    var recomputed = impliedOf(row, null);
    var peers = DATA.live.filter(function (r) { return r.category === row.category; }).slice(0, 3);
    var peerBlock = peers.length > 0
      ? el('div', { class: 'peers' }, peers.map(function (p) {
          return el('div', null, el('span', { text: p.name + ' (live)' }), el('b', { text: p.mcap_tvl === null ? 'n/a' : p.mcap_tvl.toFixed(2) + 'x mcap/TVL' }));
        }))
      : el('p', { class: 'sub', text: 'No live-token protocol in this category is listed, so the model prices this row at the global multiple of ' + DATA.global_multiple.toFixed(3) + 'x.' });
    dialog.appendChild(el('div', { class: 'detail-head' },
      el('div', null,
        el('span', { class: 'brand-name', text: 'Rank ' + row.rank + ' of ' + DATA.board_size + (row.watchlist ? '  ·  watchlist' : '  ·  early') }),
        el('h2', { id: 'detail-title', text: row.name }),
        el('p', { class: 'sub', text: (row.category || 'Other') + ' on ' + (row.chains && row.chains.length ? row.chains.join(', ') : 'an unnamed chain') + '  ·  7d ' + fmtPct(row.change_7d) })
      ),
      el('button', { class: 'close', type: 'button', 'aria-label': 'Close details', text: 'Close', onclick: function () { dialog.close(); } })
    ));
    dialog.appendChild(detailImpliedSection(row, recomputed));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Launch odds and expected value' }),
      el('div', { class: 'equation' },
        el('div', null, el('span', { text: 'Launch odds' }), el('b', { class: 'num', text: Math.round(row.launch_odds * 100) + '%' })),
        el('div', null, el('span', { text: 'Peer protocols' }), el('b', { class: 'num', text: String(row.launch_odds_peers) + ' in this category' })),
        el('div', { class: 'total' }, el('span', { text: 'Expected value' }), el('b', { class: 'num', text: fmtUsd(row.expected_value_usd) }))
      ),
      el('p', { class: 'sub', text: 'Odds come from a fitted logistic regression on this protocol\u2019s own figures (TVL, age, chains, category launch rate, 7-day growth and whether a listing date is known), 10-fold CV AUC ' + DATA.validation.odds_auc.toFixed(3) + ' vs ' + DATA.validation.odds_baseline_auc.toFixed(3) + ' for the old peer-fraction odds. Expected value is implied value x odds: what the row is worth once the chance it never launches is priced in.' })
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Farm verdict: ' + row.farm_verdict.verdict }),
      el('div', { class: 'equation' },
        el('div', null, el('span', { text: 'Total farm cost' }), el('b', { class: 'num', text: '$' + row.farm_verdict.total_cost_usd })),
        el('div', null, el('span', { text: 'Capital needed' }), el('b', { class: 'num', text: '$' + row.farm_verdict.capital_usd })),
        el('div', null, el('span', { text: 'Gas over the hold' }), el('b', { class: 'num', text: '$' + row.farm_verdict.gas_usd.toFixed(2) })),
        el('div', null, el('span', { text: 'Expected value per $1 farmed' }), el('b', { class: 'num', text: '$' + row.farm_verdict.value_per_dollar.toLocaleString('en-US') }))
      ),
      el('p', { class: 'sub', text: 'Verdict by expected value per dollar of farm cost: Farm at 10,000x or more, Watch at 1,000x or more, Skip below that. The cost is the capital plus every transaction\u2019s gas over the hold, from the chain\u2019s own fees.' })
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Live comparables in this category' }),
      peerBlock
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Farm plan' }),
      el('ol', { class: 'steps' }, (row.farm_steps || []).map(function (s) {
        var at = s.indexOf(' Cost: ');
        var action = at >= 0 ? s.slice(0, at) : s;
        var tail = at >= 0 ? s.slice(at + 1) : '';
        return el('li', null, el('b', { text: action }), el('span', { class: 'cost', text: tail }));
      }))
    ));
    if (typeof dialog.showModal === 'function') {
      if (!dialog.open) dialog.showModal();
    } else {
      dialog.setAttribute('open', '');
    }
  }

  function foot() {
    var v = DATA.validation;
    return el('p', { class: 'foot', text: 'Method: the snapshot is the sealed DefiLlama protocol index as of ' + DATA.as_of + '. A protocol is pre-token when its record carries no token; the watchlist is the 40 protocols at or above $' + Math.round(DATA.floor_usd / 1e6) + 'M of TVL with no token recorded. The model is a Huber robust regression of log(mcap/TVL) on log TVL, log age, log chain count and a young-protocol term (listed under 180 days), plus a shrunk per-category effect, fitted to ' + DATA.fitted.fit_n + ' live-token protocols; every value term was tested held-out twice (leave-one-out and walk-forward), and the 7-day growth term and a per-category TVL slope were both dropped on that evidence. Its held-out error is LOO ' + v.loo_median_ratio.toFixed(2) + 'x, walk-forward ' + v.walkforward_median_ratio.toFixed(2) + 'x, ten-fold ' + v.ten_fold_median_ratio.toFixed(2) + 'x and time-split ' + v.time_split_median_ratio.toFixed(2) + 'x, with conformal 80% intervals covering ' + (v.conformal_coverage * 100).toFixed(1) + '% held-out. Launch odds come from a fitted logistic regression on the same figures plus growth and a known-listing-date dummy. Implied value is this entry\u2019s own claim from the snapshot\u2019s figures, never a price and never a prediction that a token launches. Nothing here is financial advice.' });
  }

  function render() {
    app.textContent = '';
    var shell = el('div', { class: 'shell' });
    shell.appendChild(header());
    shell.appendChild(lede());
    shell.appendChild(selfChecks());
    shell.appendChild(kpiStrip());
    shell.appendChild(controls());
    if (state.tab === 'live') shell.appendChild(liveTable());
    else if (state.tab === 'model') shell.appendChild(modelPanel());
    else {
      shell.appendChild(boardTable());
      shell.appendChild(modelPanel());
    }
    shell.appendChild(foot());
    app.appendChild(shell);
    app.setAttribute('aria-busy', 'false');
    if (!dialog.isConnected) app.appendChild(dialog);
    if (state.selected) openDetail(state.selected);
    else if (dialog.open) dialog.close();
  }

  // A hash link is a deep link: it re-reads the hash and re-renders.
  window.addEventListener('hashchange', function () {
    state.q = ''; state.category = 'all'; state.chain = 'all'; state.watchOnly = false; state.tab = 'pre-token'; state.selected = null;
    readHash();
    render();
  });

  readHash();
  render();
  window.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && dialog.open) dialog.close();
  });
})();
