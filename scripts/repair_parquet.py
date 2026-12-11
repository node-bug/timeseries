#!/usr/bin/env python3
"""Repair CRLF-collapsed Parquet files in the data archives.

Why this exists
---------------
``.gitattributes`` carried ``* text eol=lf`` with no ``*.parquet binary``
rule, so Git's text filter deleted the CR byte of every CRLF pair inside
Parquet files on the way into the object store. A Parquet file is
length-prefixed compressed pages with absolute byte offsets in its footer;
deleting a byte shifts every later offset, and pyarrow reports
"Corrupt snappy compressed data" or "Couldn't deserialize thrift".
488 of the daily archive's files and 276 panel partitions were committed
that way. The ``*.parquet binary`` rule stops new damage; this script
repairs the bytes already on disk by re-inserting the deleted CR bytes.

How it works
------------
``buf`` starts as the corrupted bytes. Pages are repaired left to right.
Invariant: the ``buf`` prefix before the current page equals the original
prefix (footer offsets are original coordinates, and ``buf`` coordinates
coincide there). Within a page, candidate insertions are LF positions in
``buf``; inserting CR at ``buf`` position ``i`` is tried directly.
Validation: page header parses, snappy decompresses to the header's
uncompressed size (C codec), the next page header parses at the compressed
end (or the footer for the last page), and dictionary-page content sanity
(timestamps sorted, floats plausible, session strings sorted).
Search per page: singles, pairs, triples over ``buf`` LFs in the page span;
then incremental prefix repair for dictionary pages (fix one deletion at a
time by first-bad-output movement).

Usage
-----
    python scripts/repair_parquet.py --root data/sp500_daily [--dry-run]
    python scripts/repair_parquet.py path/to/bars.parquet [...]

With ``--root`` every ``bars.parquet`` under the root is probed; corrupt
files are repaired **in place** (via a temp file + ``os.replace``) only
after the repaired bytes re-read successfully. Healthy files are left
untouched. Exit status is non-zero if any file could not be repaired.
"""
import struct
import sys
import time
import pyarrow as pa
import pyarrow.parquet as pq

_codec = pa.Codec('snappy')

def read_varint(data,pos):
    shift=0; val=0
    while True:
        b=data[pos]; pos+=1
        val |= (b&0x7f)<<shift; shift+=7
        if not (b&0x80): break
    return val,pos

def zigzag(n): return (n>>1) ^ -(n&1)

def parse_header(data,pos):
    fields={}; last_id=0
    while True:
        b=data[pos]; pos+=1
        if b==0: break
        delta=b>>4; typ=b&0x0f
        if delta==0:
            fid,pos=read_varint(data,pos); fid=zigzag(fid)
        else:
            fid=last_id+delta
        last_id=fid
        if typ in (4,5,6):
            v,pos=read_varint(data,pos); fields[fid]=zigzag(v)
        elif typ==8:
            ln,pos=read_varint(data,pos); fields[fid]=data[pos:pos+ln]; pos+=ln
        elif typ==2: fields[fid]=True
        elif typ==1: fields[fid]=False
        elif typ==3: fields[fid]=data[pos]; pos+=1
        elif typ==7: fields[fid]=struct.unpack('<d',data[pos:pos+8])[0]; pos+=8
        elif typ in (9,10):
            hb=data[pos]; pos+=1
            size=hb>>4; etyp=hb&0x0f
            if size==15: size,pos=read_varint(data,pos)
            vals=[]
            for _ in range(size):
                if etyp in (4,5,6):
                    v,pos=read_varint(data,pos); vals.append(zigzag(v))
                elif etyp==8:
                    ln,pos=read_varint(data,pos); vals.append(data[pos:pos+ln]); pos+=ln
                elif etyp==12:
                    sub,pos=parse_header(data,pos); vals.append(sub)
                elif etyp==3:
                    vals.append(data[pos]); pos+=1
                elif etyp==7:
                    vals.append(struct.unpack('<d',data[pos:pos+8])[0]); pos+=8
                elif etyp in (1,2):
                    vals.append(etyp==1)
                else: raise ValueError(f'list etyp {etyp}')
            fields[fid]=vals
        elif typ==11:
            size,pos=read_varint(data,pos)
            if size:
                hb=data[pos]; pos+=1
                kt=hb>>4; vt=hb&0x0f
                for _ in range(size):
                    for t in (kt,vt):
                        if t in (4,5,6): _,pos=read_varint(data,pos)
                        elif t==8:
                            ln,pos=read_varint(data,pos); pos+=ln
                        elif t==12: _,pos=parse_header(data,pos)
                        elif t==3: pos+=1
                        elif t==7: pos+=8
                        else: raise ValueError(f'map type {t}')
            fields[fid]=('map',size)
        elif typ==12:
            sub,pos=parse_header(data,pos); fields[fid]=sub
        else:
            raise ValueError(f'type {typ} field {fid}')
    return fields,pos

def snappy_decompress_raw(data: bytes) -> bytes:
    pos=0; shift=0; ulen=0
    while True:
        b=data[pos]; pos+=1
        ulen |= (b & 0x7f) << shift; shift+=7
        if not (b & 0x80): break
    out=bytearray()
    while pos < len(data):
        tag=data[pos]; pos+=1
        typ=tag & 0x03
        if typ==0:
            lit_len=tag>>2
            if lit_len < 60: length=lit_len+1
            else:
                nbytes=lit_len-59
                length=int.from_bytes(data[pos:pos+nbytes],'little')+1; pos+=nbytes
            out+=data[pos:pos+length]; pos+=length
        elif typ==1:
            length=((tag>>2)&0x7)+4; offset=((tag>>5)<<8)|data[pos]; pos+=1
            if offset==0 or offset>len(out): raise ValueError('bad offset')
            for _ in range(length): out.append(out[-offset])
        elif typ==2:
            length=(tag>>2)+1; offset=int.from_bytes(data[pos:pos+2],'little'); pos+=2
            if offset==0 or offset>len(out): raise ValueError('bad offset')
            for _ in range(length): out.append(out[-offset])
        else:
            length=(tag>>2)+1; offset=int.from_bytes(data[pos:pos+4],'little'); pos+=4
            if offset==0 or offset>len(out): raise ValueError('bad offset')
            for _ in range(length): out.append(out[-offset])
    if len(out)!=ulen: raise ValueError(f'ulen mismatch {len(out)} vs {ulen}')
    return bytes(out)


def _hybrid_walk(data, pos, bit_width, num_values, dict_size):
    """Walk RLE/bit-packed hybrid at data[pos:]; True if indices sane."""
    count=0
    nbytes=(bit_width+7)//8
    while count<num_values:
        if pos>=len(data): return False
        shift=0; header=0
        while True:
            if pos>=len(data): return False
            b=data[pos]; pos+=1
            header|=(b&0x7f)<<shift; shift+=7
            if not (b&0x80): break
        if header&1==0:
            run=header>>1
            if run==0: return False
            if pos+nbytes>len(data): return False
            val=int.from_bytes(data[pos:pos+nbytes],'little') if nbytes else 0
            pos+=nbytes
            if dict_size and val>=dict_size: return False
            count+=run
        else:
            groups=header>>1
            if groups==0: return False
            total=groups*8
            nbytes_packed=(bit_width*total+7)//8 if bit_width else 0
            if pos+nbytes_packed>len(data): return False
            if bit_width and dict_size:
                chunk=data[pos:pos+nbytes_packed]
                big=int.from_bytes(chunk,'little')
                mask=(1<<bit_width)-1
                for i in range(total):
                    if ((big>>(i*bit_width))&mask)>=dict_size: return False
            pos+=nbytes_packed
            count+=total
    return count>=num_values

def _rle_indices_sane(page_bytes, num_values, dict_size):
    """Validate dictionary indices in a V1 data page.

    Layout (parquet-cpp, flat nullable schema): definition levels first
    (int32 length + RLE/bit-packed hybrid at bit_width 1), then a bit-width
    byte and the indices hybrid.  Accept if the walk with def-levels skipped
    validates and the bit width can represent the dictionary; fall back to
    the no-levels walk for required fields.
    """
    if not page_bytes or dict_size<=0: return True
    import math as _m
    expected_bw = max(1, _m.ceil(_m.log2(dict_size))) if dict_size>1 else 1
    # with def levels
    if len(page_bytes)>=5:
        dlen=int.from_bytes(page_bytes[0:4],'little')
        if 0<dlen<len(page_bytes)-1:
            bw=page_bytes[4+dlen]
            if bw==expected_bw and _hybrid_walk(page_bytes, 4+dlen+1, bw, num_values, dict_size):
                return True
    # without def levels
    bw=page_bytes[0]
    if bw==expected_bw and _hybrid_walk(page_bytes, 1, bw, num_values, dict_size):
        return True
    return False

def _rle_decode_indices(page_bytes, num_values, dict_size):
    """Decode dictionary indices from a V1 data page, or None if malformed."""
    import math as _m
    if not page_bytes or dict_size<=0: return None
    expected_bw = max(1, _m.ceil(_m.log2(dict_size))) if dict_size>1 else 1
    start=None; bw=None
    if len(page_bytes)>=5:
        dlen=int.from_bytes(page_bytes[0:4],'little')
        if 0<dlen<len(page_bytes)-1 and page_bytes[4+dlen]==expected_bw:
            start=4+dlen+1; bw=expected_bw
    if start is None:
        if page_bytes[0]!=expected_bw: return None
        start=1; bw=expected_bw
    pos=start; out=[]
    nbytes=(bw+7)//8
    while len(out)<num_values:
        if pos>=len(page_bytes): return None
        shift=0; header=0
        while True:
            if pos>=len(page_bytes): return None
            b=page_bytes[pos]; pos+=1
            header|=(b&0x7f)<<shift; shift+=7
            if not (b&0x80): break
        if header&1==0:
            run=header>>1
            if run==0 or pos+nbytes>len(page_bytes): return None
            # A corrupt page can claim an astronomical run; materialising it
            # raises OverflowError instead of returning "malformed".
            if run>num_values: return None
            val=int.from_bytes(page_bytes[pos:pos+nbytes],'little') if nbytes else 0
            pos+=nbytes
            if val>=dict_size: return None
            out.extend([val]*run)
        else:
            groups=header>>1
            if groups==0: return None
            total=groups*8
            nbytes_packed=(bw*total+7)//8 if bw else 0
            if pos+nbytes_packed>len(page_bytes): return None
            if bw:
                chunk=page_bytes[pos:pos+nbytes_packed]
                big=int.from_bytes(chunk,'little')
                mask=(1<<bw)-1
                for i in range(total):
                    v=(big>>(i*bw))&mask
                    if v>=dict_size: return None
                    out.append(v)
            else:
                out.extend([0]*total)
            pos+=nbytes_packed
    return out[:num_values]


def _first_bad_output(colname, fields, out: bytes):
    import math as _math
    try: n=fields[7][1]
    except Exception: return None
    if colname=='timestamp':
        if len(out)<n*8: return len(out)
        vals=struct.unpack(f'<{n}q', out[:n*8])
        for i,v in enumerate(vals):
            # 4102444800000 is 2100-01-01 in milliseconds -- the unit the
            # archives store.  A microsecond file (pandas' default) exceeds it
            # by 1000x and every value reads as corrupt, so accept either unit:
            # the bound that matters is "a plausible epoch timestamp", and the
            # sortedness check below is what actually discriminates.
            if not (0 < v < 4102444800000000): return i*8
            if i and v<vals[i-1]: return i*8
        return None
    if colname in ('open','high','low','close'):
        if len(out)<n*8: return len(out)
        vals=struct.unpack(f'<{n}d', out[:n*8])
        _rv=0
        for i,v in enumerate(vals):
            if not (_math.isfinite(v) and 1e-4 < v < 1e7): return i*8
            if i and max(v,vals[i-1])/min(v,vals[i-1])>10:
                _rv+=1
                if _rv>2: return i*8
        return None
    if colname=='session':
        pos=0; prev=None
        for _ in range(n):
            if pos+4>len(out): return pos
            ln=struct.unpack('<i', out[pos:pos+4])[0]
            if ln<0 or ln>64 or pos+4+ln>len(out): return pos
            s=out[pos+4:pos+4+ln]
            if prev is not None and s<prev: return pos
            prev=s; pos+=4+ln
        return None
    return None

def _dict_sane(colname, fields, out):
    return _first_bad_output(colname, fields, out) is None

def try_page(buf, start, expect_next=None, colname=None, dict_size=None, dict_vals=None):
    try:
        fields,hlen=parse_header(buf,start)
    except Exception:
        return None
    comp=fields.get(3); uncomp=fields.get(2)
    if comp is None or uncomp is None or comp<=0 or uncomp<=0 or comp>10_000_000:
        return None
    pstart=hlen
    if pstart+comp>len(buf): return None
    try:
        out=_codec.decompress(bytes(buf[pstart:pstart+comp]), decompressed_size=uncomp)
    except Exception:
        return None
    if len(out)!=uncomp: return None
    if colname is not None and fields.get(1)==2 and not _dict_sane(colname, fields, bytes(out)):
        return None
    if fields.get(1)==0 and dict_size:
        try: nv=fields[5][1]
        except Exception: nv=None
        if nv is not None and not _rle_indices_sane(bytes(out), nv, dict_size):
            return None
        if nv is not None and dict_size>1:
            idx=_rle_decode_indices(bytes(out), nv, dict_size)
            if idx is None or set(idx) != set(range(dict_size)):
                return None
            if colname in ('open','high','low','close') and dict_vals is not None:
                vals=[dict_vals[i] for i in idx]
                _viol=0
                for i in range(1,len(vals)):
                    a,b=vals[i-1],vals[i]
                    if a>0 and b>0 and max(a,b)/min(a,b)>5:
                        _viol+=1
                        if _viol>2: return None
    nxt=pstart+comp
    if expect_next=='footer':
        pass
    elif expect_next is not None:
        try: nf,_=parse_header(buf,nxt)
        except Exception: return None
        if nf.get(3) is None or nf.get(2) is None: return None
    return fields,hlen,nxt

def _page_span(buf, ps, next_ps, footer_start_buf):
    end = next_ps if next_ps is not None else footer_start_buf
    return end

def _snappy_decompress_partial(blk: bytes):
    """Decompress complete elements until stream breaks; return output prefix."""
    pos=0; shift=0; ulen=0
    try:
        while True:
            b=blk[pos]; pos+=1
            ulen |= (b & 0x7f) << shift; shift+=7
            if not (b & 0x80): break
    except Exception:
        return b''
    out=bytearray()
    try:
        while pos < len(blk):
            tag=blk[pos]; pos+=1
            typ=tag & 0x03
            if typ==0:
                lit_len=tag>>2
                if lit_len < 60: length=lit_len+1
                else:
                    nbytes=lit_len-59
                    length=int.from_bytes(blk[pos:pos+nbytes],'little')+1; pos+=nbytes
                if pos+length>len(blk): break
                out+=blk[pos:pos+length]; pos+=length
            elif typ==1:
                length=((tag>>2)&0x7)+4; offset=((tag>>5)<<8)|blk[pos]; pos+=1
                if offset==0 or offset>len(out): break
                for _ in range(length): out.append(out[-offset])
            elif typ==2:
                length=(tag>>2)+1; offset=int.from_bytes(blk[pos:pos+2],'little'); pos+=2
                if offset==0 or offset>len(out): break
                for _ in range(length): out.append(out[-offset])
            else:
                length=(tag>>2)+1; offset=int.from_bytes(blk[pos:pos+4],'little'); pos+=4
                if offset==0 or offset>len(out): break
                for _ in range(length): out.append(out[-offset])
    except Exception:
        pass
    return bytes(out)

def _prefix_valid_len(colname, fields, out: bytes):
    """Bytes of decompressed output that are plausible (prefix)."""
    import math as _math
    try: fields[7][1]
    except Exception: return 0
    if colname=='timestamp':
        vals=struct.unpack(f'<{len(out)//8}q', out[:(len(out)//8)*8]) if len(out)>=8 else ()
        prev=None
        for i,v in enumerate(vals):
            if not (0 < v < 4102444800000000): return i*8  # see _first_bad_output
            if prev is not None and v<prev: return i*8
            prev=v
        return len(vals)*8
    if colname in ('open','high','low','close'):
        vals=struct.unpack(f'<{len(out)//8}d', out[:(len(out)//8)*8]) if len(out)>=8 else ()
        _rv=0
        for i,v in enumerate(vals):
            if not (_math.isfinite(v) and 1e-4 < v < 1e7): return i*8
            if i and max(v,vals[i-1])/min(v,vals[i-1])>10:
                _rv+=1
                if _rv>2: return i*8
        return len(vals)*8
    if colname=='session':
        pos=0; prev=None
        while pos+4<=len(out):
            ln=struct.unpack('<i', out[pos:pos+4])[0]
            if ln<0 or ln>64 or pos+4+ln>len(out): break
            s=out[pos+4:pos+4+ln]
            if prev is not None and s<prev: break
            # date shape YYYY-MM-DD
            if len(s)==10 and not (s[4:5]==b'-' and s[7:8]==b'-'): break
            prev=s; pos+=4+ln
        return pos
    return len(out)


def _snappy_walk_progress(blk: bytes):
    """(elements_completed, output_len, input_pos) reached before stream break."""
    pos=0; shift=0; ulen=0
    try:
        while True:
            b=blk[pos]; pos+=1
            ulen |= (b & 0x7f) << shift; shift+=7
            if not (b & 0x80): break
    except Exception:
        return (0,0,pos)
    out_len=0; elems=0
    try:
        while pos < len(blk):
            tag=blk[pos]; pos+=1
            typ=tag & 0x03
            if typ==0:
                lit_len=tag>>2
                if lit_len < 60: length=lit_len+1
                else:
                    nbytes=lit_len-59
                    length=int.from_bytes(blk[pos:pos+nbytes],'little')+1; pos+=nbytes
                if pos+length>len(blk): break
                pos+=length; out_len+=length
            elif typ==1:
                length=((tag>>2)&0x7)+4; offset=((tag>>5)<<8)|blk[pos]; pos+=1
                if offset==0 or offset>out_len: break
                out_len+=length
            elif typ==2:
                length=(tag>>2)+1; offset=int.from_bytes(blk[pos:pos+2],'little'); pos+=2
                if offset==0 or offset>out_len: break
                out_len+=length
            else:
                length=(tag>>2)+1; offset=int.from_bytes(blk[pos:pos+4],'little'); pos+=4
                if offset==0 or offset>out_len: break
                out_len+=length
            elems+=1
    except Exception:
        pass
    return (elems,out_len,pos)


def _data_prefix_score(page_bytes, num_values, dict_size):
    """(valid_indices, input_bytes_consumed) prefix score for a data page."""
    import math as _m
    if not page_bytes or dict_size<=0: return (0,0)
    expected_bw = max(1, _m.ceil(_m.log2(dict_size))) if dict_size>1 else 1
    # locate indices start (skip def levels if present)
    start=None; bw=None
    if len(page_bytes)>=5:
        dlen=int.from_bytes(page_bytes[0:4],'little')
        if 0<dlen<len(page_bytes)-1 and page_bytes[4+dlen]==expected_bw:
            start=4+dlen+1; bw=expected_bw
    if start is None:
        if page_bytes[0]!=expected_bw: return (0,0)
        start=1; bw=expected_bw
    pos=start; count=0
    nbytes=(bw+7)//8
    while count<num_values:
        if pos>=len(page_bytes): break
        shift=0; header=0
        ok=True
        while True:
            if pos>=len(page_bytes): ok=False; break
            b=page_bytes[pos]; pos+=1
            header|=(b&0x7f)<<shift; shift+=7
            if not (b&0x80): break
        if not ok: break
        if header&1==0:
            run=header>>1
            if run==0 or pos+nbytes>len(page_bytes): break
            val=int.from_bytes(page_bytes[pos:pos+nbytes],'little') if nbytes else 0
            pos+=nbytes
            if val>=dict_size: break
            count+=run
        else:
            groups=header>>1
            if groups==0: break
            total=groups*8
            nbytes_packed=(bw*total+7)//8 if bw else 0
            if pos+nbytes_packed>len(page_bytes): break
            bad=False
            if bw:
                chunk=page_bytes[pos:pos+nbytes_packed]
                big=int.from_bytes(chunk,'little')
                mask=(1<<bw)-1
                for i in range(total):
                    if ((big>>(i*bw))&mask)>=dict_size: bad=True; break
            if bad: break
            pos+=nbytes_packed
            count+=total
    return (count, pos)


def _input_pos_of_output(blk: bytes, target_out: int):
    """Input pos (in blk) where output reaches target_out, or None."""
    pos=0; shift=0; ulen=0
    try:
        while True:
            b=blk[pos]; pos+=1
            ulen |= (b & 0x7f) << shift; shift+=7
            if not (b & 0x80): break
    except Exception:
        return None
    out_len=0
    while pos < len(blk):
        tag=blk[pos]; pos+=1; typ=tag&3
        if typ==0:
            code=tag>>2
            if code<60: length=code+1
            else:
                nb=code-59; length=int.from_bytes(blk[pos:pos+nb],'little')+1; pos+=nb
            if out_len+length>=target_out:
                return pos+(target_out-out_len)
            pos+=length; out_len+=length
        elif typ==1:
            length=((tag>>2)&7)+4; pos+=1
            if out_len+length>=target_out: return pos
            out_len+=length
        elif typ==2:
            length=(tag>>2)+1; pos+=2
            if out_len+length>=target_out: return pos
            out_len+=length
        else:
            length=(tag>>2)+1; pos+=4
            if out_len+length>=target_out: return pos
            out_len+=length
    return None


def repair_page_incremental(buf, ps, colname, expect_next, dict_size=None, dict_vals=None):
    """Fix dict page deletions one at a time, best-score first.

    Each round scores every candidate LF insertion by (valid output prefix,
    decompressed length) and keeps the best.  First-progress acceptance was
    tried and rejected: wrong insertions can extend the valid prefix a
    little by chance and compound.  Best-score jumps the prefix by whole
    entries (17010 -> 56056 bytes on AEE's session page).
    """
    def _score(b):
        f,h=parse_header(b,ps)
        blk=bytes(b[h:h+f[3]])
        try:
            out=snappy_decompress_raw(blk)
        except Exception:
            out=_snappy_decompress_partial(blk)
        if f.get(1)==0 and dict_size:
            try: nv=f[5][1]
            except Exception: nv=0
            return _data_prefix_score(out, nv, dict_size)
        return (_prefix_valid_len(colname, f, out), len(out))
    for _round in range(16):
        if try_page(buf, ps, expect_next=expect_next, colname=colname, dict_size=dict_size, dict_vals=dict_vals) is not None:
            return True
        try:
            fields,hlen=parse_header(buf,ps)
            base=_score(buf)
        except Exception:
            return False
        comp=fields.get(3)
        if comp is None: return False
        span_end=hlen+comp+16
        cands=[i for i in range(ps, min(span_end, len(buf))) if buf[i]==0x0A]
        # Proximity first: map first-bad output back to input pos; the true
        # deletion sits at an LF within a few bytes of it.  Best-score greedy
        # alone falls for spurious tiny gains elsewhere (EXPD round 0).
        _bad=None; _out=None; _blk=b''
        try:
            _blk=bytes(buf[hlen:hlen+comp])
            try:
                _out=snappy_decompress_raw(_blk)
            except Exception:
                _out=_snappy_decompress_partial(_blk)
            if fields.get(1)==2:
                _bad=_prefix_valid_len(colname, fields, _out)
                if _bad>=len(_out): _bad=None
        except Exception:
            _bad=None; _out=None
        if _bad is not None:
            _ip=_input_pos_of_output(_blk, _bad)
            if _ip is not None:
                _target=hlen+_ip
                _near=[c for c in cands if abs(c-_target)<=96]
                _near_best=None
                for pp in _near:
                    buf.insert(pp,0x0D)
                    try: sc=_score(buf)
                    except Exception: sc=None
                    del buf[pp]
                    if sc is not None and sc>base and (_near_best is None or sc>_near_best[0]):
                        _near_best=(sc,pp)
                if _near_best is not None:
                    buf.insert(_near_best[1],0x0D)
                    continue
        best=None
        for p in cands:
            buf.insert(p,0x0D)
            try:
                sc=_score(buf)
            except Exception:
                sc=None
            del buf[p]
            if sc is not None and (best is None or sc>best[0]):
                best=(sc,p)
        if best is None or best[0]<=base:
            # Plateau: no single insertion extends the valid prefix (two
            # deletions close together can mask each other).  Try pairs.
            best_pair=None
            # Adjacent deletions (CR LF CR LF collapsed) put the second site
            # one byte after an LF, not on an LF: widen candidates to LF+1.
            pcands=sorted(set(cands) | {c+1 for c in cands if c+1 < len(buf)})
            for ai in range(len(pcands)):
                for bi in range(ai+1,len(pcands)):
                    pp,qq=pcands[ai],pcands[bi]
                    buf.insert(pp,0x0D); buf.insert(qq+1,0x0D)
                    try:
                        sc=_score(buf)
                    except Exception:
                        sc=None
                    del buf[qq+1]; del buf[pp]
                    if sc is not None and (best_pair is None or sc>best_pair[0]):
                        best_pair=(sc,pp,qq)
            if best_pair is None or best_pair[0]<=base:
                return False
            buf.insert(best_pair[1],0x0D); buf.insert(best_pair[2]+1,0x0D)
            continue
        buf.insert(best[1],0x0D)
    return try_page(buf, ps, expect_next=expect_next, colname=colname, dict_size=dict_size, dict_vals=dict_vals) is not None

def repair_file(path: str, out_path: str) -> dict:
    orig=open(path,'rb').read()
    f=pq.ParquetFile(path)
    rg=f.metadata.row_group(0)
    pages=[]  # (target_start, colname)
    for i in range(rg.num_columns):
        c=rg.column(i)
        pages.append((c.dictionary_page_offset, c.path_in_schema))
        if c.data_page_offset!=c.dictionary_page_offset:
            pages.append((c.data_page_offset, c.path_in_schema))
    pages=sorted(set(pages))
    buf=bytearray(orig)
    n_inserted=0
    dict_size_map={}
    def _dvals(col):
        if col not in ('open','high','low','close'): return None
        for (st,cn) in pages:
            if cn==col:
                try:
                    hf,hh=parse_header(buf, st)
                    if hf.get(1)==2 and _dict_sane(col, hf, _codec.decompress(bytes(buf[hh:hh+hf[3]]), decompressed_size=hf[2])):
                        out=_codec.decompress(bytes(buf[hh:hh+hf[3]]), decompressed_size=hf[2])
                        n=hf[7][1]
                        return list(struct.unpack(f'<{n}d', out[:n*8]))
                except Exception:
                    pass
                break
        return None
    def _ds(col):
        if col in dict_size_map: return dict_size_map[col]
        # find dict page start for col
        for (st,cn) in pages:
            if cn==col:
                try:
                    hf,_=parse_header(buf, st)
                    if hf.get(1)==2:
                        dict_size_map[col]=hf[7][1]
                        return dict_size_map[col]
                except Exception:
                    pass
                break
        return None
    for idx,(ps,colname) in enumerate(pages):
        expect_next = 'footer' if idx==len(pages)-1 else pages[idx+1][0]
        # buf coords == target coords at ps (prefix repaired)
        if try_page(buf, ps, expect_next=expect_next, colname=colname, dict_size=_ds(colname), dict_vals=_dvals(colname)) is not None:
            continue
        # page span in buf coords: [ps, next_target) but buf end is next_target - unfixed_in_page; scan with slack
        span_end = (pages[idx+1][0] if idx+1<len(pages) else len(buf)-8-f.metadata.serialized_size+n_inserted)
        cands=[i for i in range(ps, min(span_end+16, len(buf))) if buf[i]==0x0A]
        found=None
        # singles
        for p in cands:
            buf.insert(p,0x0D)
            if try_page(buf, ps, expect_next=expect_next, colname=colname, dict_size=_ds(colname), dict_vals=_dvals(colname)) is not None:
                found=(p,); break
            del buf[p]
        # pairs
        if found is None:
            for ai in range(len(cands)):
                if found: break
                for bi in range(ai+1,len(cands)):
                    p,q=cands[ai],cands[bi]
                    buf.insert(p,0x0D); buf.insert(q+1,0x0D)
                    if try_page(buf, ps, expect_next=expect_next, colname=colname, dict_size=_ds(colname), dict_vals=_dvals(colname)) is not None:
                        found=(p,q); break
                    del buf[q+1]; del buf[p]
        # triples (bounded: C(n,3) explodes; large pages go incremental instead)
        if found is None and len(cands) <= 130:
            for ai in range(len(cands)):
                if found: break
                for bi in range(ai+1,len(cands)):
                    if found: break
                    for ci in range(bi+1,len(cands)):
                        p,q,r=cands[ai],cands[bi],cands[ci]
                        buf.insert(p,0x0D); buf.insert(q+1,0x0D); buf.insert(r+2,0x0D)
                        if try_page(buf, ps, expect_next=expect_next, colname=colname, dict_size=_ds(colname), dict_vals=_dvals(colname)) is not None:
                            found=(p,q,r); break
                        del buf[r+2]; del buf[q+1]; del buf[p]
        # quadruples, only when the candidate set is small enough to afford:
        # a data page can lose four CRs (PYPL close page: 10 candidates,
        # C(10,4)=210 trials) and the incremental path below only handles
        # dictionary pages, so without this such a page is unrepairable.
        if found is None and len(cands) <= 24:
            import itertools as _it
            for combo in _it.combinations(cands, 4):
                for j, p in enumerate(combo):
                    buf.insert(p + j, 0x0D)
                if try_page(buf, ps, expect_next=expect_next, colname=colname, dict_size=_ds(colname), dict_vals=_dvals(colname)) is not None:
                    found=combo; break
                for j in range(len(combo) - 1, -1, -1):
                    del buf[combo[j] + j]
        if found is None:
            # incremental for dict pages (type 2): check header type
            try: parse_header(buf,ps)
            except Exception: pass
            if repair_page_incremental(buf, ps, colname, expect_next, dict_size=_ds(colname), dict_vals=_dvals(colname)):
                n_inserted = len(buf)-len(orig)
                continue
            return {'ok':False,'failed_page':ps,'col':colname,'inserted_so_far':len(buf)-len(orig)}
        n_inserted=len(buf)-len(orig)
    open(out_path,'wb').write(bytes(buf))
    import pandas as pd
    try:
        df=pd.read_parquet(out_path)
        return {'ok':True,'inserted':len(buf)-len(orig),'rows':len(df)}
    except Exception as e:
        return {'ok':False,'error':str(e)[:200],'inserted':len(buf)-len(orig)}

def _is_readable(path: str) -> bool:
    try:
        import pandas as pd
        pd.read_parquet(path)
        return True
    except Exception:
        return False


def _repair_in_place(path: str) -> dict:
    """Repair ``path`` in place, only after the repaired bytes re-read cleanly."""
    import os
    import tempfile

    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".repair.parquet")
    os.close(fd)
    try:
        result = repair_file(path, tmp)
        if not result.get("ok"):
            return result
        # repair_file already re-read the output; read once more from the temp
        # path so the replace below is gated on bytes that are known-good.
        if not _is_readable(tmp):
            return {"ok": False, "error": "repaired bytes do not re-read"}
        os.replace(tmp, path)
        return result
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def main(argv=None) -> int:
    import argparse
    import glob
    import os

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", help="Parquet files to repair in place")
    ap.add_argument("--root", default=None,
                    help="archive root; every bars.parquet under it is probed")
    ap.add_argument("--dry-run", action="store_true",
                    help="list corrupt files without repairing them")
    args = ap.parse_args(argv)

    files = list(args.paths)
    if args.root:
        files += sorted(glob.glob(os.path.join(args.root, "**", "bars.parquet"),
                                   recursive=True))
    if not files:
        ap.error("give at least one path or --root")

    corrupt = [p for p in files if not _is_readable(p)]
    print(f"probed {len(files)} file(s); {len(corrupt)} corrupt", flush=True)
    if args.dry_run:
        for p in corrupt:
            print(f"  corrupt: {p}")
        return 1 if corrupt else 0

    failed = []
    for n, path in enumerate(corrupt, start=1):
        started = time.time()
        try:
            result = _repair_in_place(path)
        except Exception as exc:  # noqa: BLE001 - report and continue with the rest
            result = {"ok": False, "error": repr(exc)}
        print(f"[{n}/{len(corrupt)}] {path} -> {result} ({time.time() - started:.1f}s)",
              flush=True)
        if not result.get("ok"):
            failed.append(path)
    print(f"repaired {len(corrupt) - len(failed)}/{len(corrupt)}; failed: {len(failed)}")
    for p in failed:
        print(f"  FAILED: {p}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
