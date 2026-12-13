"""Per-image exact RGB reuse, no cross-image state or normalized score caching."""
import contextlib,copy,math,collections
@contextlib.contextmanager
def reuse(worker,rgb_key,mode):
    if mode not in ('baseline','predict','scores','both'): raise ValueError(mode)
    stats=collections.Counter(); current=None; last=None; entries={}
    op,os=worker.predict,worker.score
    hp,hs='predict' in worker.__dict__,'score' in worker.__dict__
    def pred(im):
        nonlocal current,last
        key=rgb_key(im); stats['predict_requested']+=1
        if mode in ('predict','both') and current==key and last is not None:
            stats['predict_reused']+=1
            return copy.copy(last)
        result=op(im);current=key;last=copy.copy(result);stats['predict_rpc']+=1
        return result
    def score(strings):
        if current is None:raise RuntimeError('score without observation')
        strings=list(dict.fromkeys(strings));stats['score_requested']+=1;stats['raw_requested']+=len(strings)
        def call(items):
            stats['score_rpc']+=1;stats['raw_rpc']+=len(items)
            r=os(items)
            if r['scores'] is not None:
                assert set(r['scores'])==set(items)
                assert all(v is None or math.isfinite(v) for v in r['scores'].values())
            else:stats['unavailable']+=1
            return r
        if mode not in ('scores','both'):return call(strings)
        entry=entries.get(current)
        # Only successful whole-request results certify the native EOS contract.
        # Overlength and unknown support always use the original complete request.
        if entry is None or any(len(s)>entry['meta']['supported_len'] for s in strings):
            r=call(strings)
            if r['scores'] is not None:
                entries[current]={'meta':{k:v for k,v in r.items() if k!='scores'},'raw':dict(r['scores'])}
            return r
        raw=entry['raw'];missing=[s for s in strings if s not in raw]
        if missing:
            r=call(missing)
            meta={k:v for k,v in r.items() if k!='scores'}
            if r['scores'] is None or meta!=entry['meta']:
                entries.pop(current,None);return call(strings)
            raw.update(r['scores'])
        else:stats['score_rpc_avoided']+=1
        stats['raw_reused']+=len(strings)-len(missing)
        return dict(entry['meta'],scores={s:raw[s] for s in strings})
    worker.predict=pred;worker.score=score
    try:yield stats
    finally:
        if hp:worker.predict=op
        else:del worker.predict
        if hs:worker.score=os
        else:del worker.score
