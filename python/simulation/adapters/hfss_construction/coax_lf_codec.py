"""Closed v242 LF serialization codec; not a general quantity/context decoder.

The numeric calculator fingerprint is an observed encoding of the one recorded
fresh LF constructor. It does not establish a universal quantity enum or native
functional accuracy; post-solve units/consistency and scientific gates remain.
"""
import ast
import re

SCHEMA='metaclaw.coax-lf-v242-source-codec/3'
EXPRESSION='CoaxCommonCopperLoss'
CONTEXT=('0','0','2','0','false','false','-1','1','0','1','1',"''",'0','0')
BLANK_QUERIES=[('GetMatchedObjectName',['*'])]+[('GetObjectsInGroup',[name])
    for name in ['Solids','Sheets','Lines','Unclassified']]+[('GetSetups',[]),('GetExcitations',[])]


def require(ok,message):
    if not ok:raise ValueError('LF closed native codec: '+message)


def decode_quotes_once(raw):
    """Decode only the observed AEDT backslash-single-quote escape, once."""
    require(isinstance(raw,str)and len(raw)<=4096,'Bounded native scalar text required')
    out=[];index=0
    while index<len(raw):
        char=raw[index]
        require(ord(char)>=32,'Native control characters are not admitted')
        if char=='\\':
            require(index+1<len(raw)and raw[index+1]=="'",'Unsupported/double native escape')
            out.append("'");index+=2
        else:out.append(char);index+=1
    return ''.join(out)


def rf_equal(expected,observed,*,dimension,quantities):
    return quantities.quantities_equal(expected,observed,dimension=dimension,
        allow_unit_conversion=True,rel_tol=0.,abs_tol=0.)


def blank_getter_records(rows):
    require(isinstance(rows,list)and len(rows)==len(BLANK_QUERIES),'Complete direct native blank-query proof required')
    for row,(method,args)in zip(rows,BLANK_QUERIES):
        require(row.get('method')==method and row.get('arguments')==args
            and row.get('raw_return_type')in('list','tuple')and 'raised_type'not in row,
            'Unknown/changed native blank-query method/type proof')
        value=ast.literal_eval(row.get('raw_return_representation',''))
        require(type(value).__name__==row['raw_return_type']and len(value)==0,
            'Recorded native blank query must actually be an empty typed array')
    return True


def presence_record(row,expected):
    require(isinstance(row,dict)and row.get('method')=='DoesNamedExpressionExists'
        and row.get('arguments')==[EXPRESSION]and row.get('raw_return_type')in('bool','int')
        and 'raised_type'not in row,'Actual finite source-owned native presence getter required')
    value=ast.literal_eval(row.get('raw_return_representation',''))
    require(type(value).__name__==row['raw_return_type']and value in ((True,1)if expected else(False,0)),
        'Recorded source-owned native presence differs')
    return True


def adaptive_entries(document,root,*,quantities):
    """Unique parent, both repeated AdaptAt children; no first-match selection."""
    text=document.block_bytes(root+('MultipleAdaptiveFreqsSetup',)).decode('utf-8-sig')
    stack=[];rows=[];row=None
    for line in text.splitlines():
        stripped=line.strip()
        if not stripped:continue
        begin=re.fullmatch(r"\$begin '([^']+)'",stripped)
        end=re.fullmatch(r"\$end '([^']+)'",stripped)
        if begin:
            if not stack:require(begin[1]=='MultipleAdaptiveFreqsSetup','Exact unique adaptive parent required')
            else:
                require(stack==['MultipleAdaptiveFreqsSetup']and begin[1]=='AdaptAt','Unknown adaptive child/nesting')
                row={}
            stack.append(begin[1])
        elif end:
            require(stack and stack[-1]==end[1],'Unbalanced native adaptive record')
            if end[1]=='AdaptAt':
                require(set(row)=={'Frequency','Delta'},'Exact Frequency/Delta fields required')
                rows.append(row);row=None
            stack.pop()
        else:
            require(stack==['MultipleAdaptiveFreqsSetup','AdaptAt'],'Unbound adaptive property')
            item=re.fullmatch(r'(Frequency|Delta)\s*=\s*(.+)',stripped)
            require(item is not None and item[1]not in row,'Unknown/duplicate adaptive property')
            value=item[2]
            if value.startswith("'"):
                require(value.endswith("'"),'Unbalanced native frequency scalar')
                value=decode_quotes_once(value[1:-1])
            row[item[1]]=value
    require(not stack and len(rows)==2,'Exactly two complete AdaptAt records required')
    for row,frequency in zip(rows,['100MHz','14.01GHz']):
        require(quantities.quantities_equal(frequency,row['Frequency'],dimension='frequency',allow_unit_conversion=True)
            and quantities.quantities_equal(1e-5,row['Delta'],dimension='dimensionless'),
            'Actual adaptive frequency/Delta differs from frozen source')
    return rows


def context_fingerprint(lines,children):
    require(not children,'Observed LF context has no child override block')
    values=[line for line in lines if line.startswith('SimValueContext')]
    require(len(values)==1,'One complete native SimValueContext required')
    match=re.fullmatch(r'SimValueContext\((.*)\)',values[0])
    require(match is not None and tuple(v.strip()for v in match[1].split(','))==CONTEXT,
        'The exact opaque 14-slot LF context fingerprint changed')
    unknown=[line for line in lines if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*\s*=.*',line)
        and line!=values[0]]
    require(not unknown,'Unknown native cache record cannot be dropped')
    return dict(raw=values[0],opaque_slots=list(CONTEXT),slot_semantics_decoded=False,
        scope='Observed v242 LF-only empty-request context serialization; no general context alias')


def calls(text):
    lines=[line.strip()for line in text.splitlines()if line.strip()]
    require(lines and lines[0]=="$begin 'Named_Expression'"and lines[-1]=="$end 'Named_Expression'",
        'One complete native named-expression block required')
    result=[]
    for line in lines[1:-1]:
        parsed=ast.parse(line,mode='eval').body
        require(isinstance(parsed,ast.Call)and isinstance(parsed.func,ast.Name)and not parsed.keywords
            and all(isinstance(v,ast.Constant)and type(v.value)in(str,int)for v in parsed.args),
            'Unknown native calculator statement/operand')
        result.append((parsed.func.id,[v.value for v in parsed.args]))
    return result


def numeric_named_definition(text,*,native_ids):
    parsed=calls(text)
    require(len(parsed)==11 and parsed[0]==('Name',[EXPRESSION])
        and parsed[1][0]=='ExpressionID'and len(parsed[1][1])==1
        and type(parsed[1][1][0])is int and 0<parsed[1][1][0]<2**31,'Native expression identity/metadata differs')
    expected=[]
    for name in ['inner_conductor','outer_conductor']:
        identifier=native_ids[name]
        require(type(identifier)is int and 0<identifier<2**31,'Fresh native body ID required')
        expected.extend([('Fundamental_Quantity',[4]),('EnterSurface',[name,identifier]),
            ('Operation',['SurfaceValue']),('Operation',['Integrate'])])
    expected.append(('Operation',['+']))
    require(parsed[2:]==expected,'Closed native ordered quantity/surface/ID/integral fingerprint differs')
    return dict(schema=SCHEMA,actual_commands=parsed,native_expression_id=parsed[1][1][0],
        native_body_ids=dict(native_ids),universal_quantity_4_meaning_asserted=False,
        native_functional_accuracy_qualified=False,postsolve_functional_consistency_required=True)


def symbolic_export_definition(text):
    """Exact observed SaveNamedExpressions export, distinct from project CLC."""
    require(isinstance(text,str)and 0<len(text)<=65536 and '\\'not in text,
        'Bounded closed symbolic export without unobserved escapes required')
    parsed=calls(text)
    expression='+(Integrate(Surface(inner_conductor), SurfaceLossDensity), Integrate(Surface(outer_conductor), SurfaceLossDensity))'
    expected=[('Name',[EXPRESSION]),('Expression',[expression])]
    for name in ['inner_conductor','outer_conductor']:
        expected.extend([('Fundamental_Quantity',['SurfaceLossDensity']),('EnterSurface',[name]),
            ('Operation',['SurfaceValue']),('Operation',['Integrate'])])
    expected.append(('Operation',['+']))
    require(parsed==expected,'Complete symbolic export name/expression/quantity/surface/operation identity differs')
    return dict(schema=SCHEMA,verified=True,actual_commands=parsed,average_SI_W=True,
        extra_half_factor=False,bulk_loss_substitution=False,stored_numeric_definition_substituted=False,
        native_functional_accuracy_qualified=False,postsolve_functional_consistency_required=True)


def owned_named_definition(document):
    root=('AnsoftProject','HFSSModel','FieldsReporter','FieldsCalculator')
    text=document.block_bytes(root).decode('utf-8-sig')
    stack=[];start=None;matches=[];lines=text.splitlines()
    for index,line in enumerate(lines):
        begin=re.fullmatch(r"\s*\$begin '([^']+)'\s*",line)
        end=re.fullmatch(r"\s*\$end '([^']+)'\s*",line)
        if begin:
            if len(stack)==1 and begin[1]=='Named_Expression':start=index
            stack.append(begin[1])
        elif end:
            require(stack and stack[-1]==end[1],'Unbalanced FieldsCalculator source')
            if len(stack)==2 and end[1]=='Named_Expression':
                block='\n'.join(lines[start:index+1])
                if re.search(r"\bName\('"+EXPRESSION+r"'\)",block):matches.append(block)
                start=None
            stack.pop()
    require(not stack and len(matches)==1,'One exact source-owned named expression required')
    return matches[0]


def pp_defaults(document,*,quantities):
    root=('AnsoftProject','HFSSModel','ModelSetup','PostProcessingVariables')
    text=document.block_bytes(root).decode('utf-8-sig');rows={}
    for line in text.splitlines()[1:-1]:
        if not line.strip():continue
        parsed=ast.parse(line.strip(),mode='eval').body
        require(isinstance(parsed,ast.Call)and isinstance(parsed.func,ast.Name)
            and parsed.func.id=='PostProcessingVariableProp'and len(parsed.args)>=4 and not parsed.keywords,
            'Only design-owned native postprocessing variable records admitted')
        initial=parsed.args[:4]
        require(all(isinstance(v,ast.Constant)and type(v.value)is str for v in initial),
            'Actual PP variable name/type/default literals required')
        name,kind,unused,value=[v.value for v in initial]
        require(name not in rows and kind=='UD'and unused=='','Duplicate/foreign PP variable identity or type')
        rows[name]=dict(value=value,raw_record=line.strip())
    require(set(rows)=={'postCoaxP1','postCoaxP2'},'Exact saved design PP roster required')
    for name,expected in [('postCoaxP1','1W'),('postCoaxP2','0W')]:
        require(rf_equal(expected,rows[name]['value'],dimension='power',quantities=quantities),
            'Actual saved RF PP default changed')
    return dict(scope='design ModelSetup/PostProcessingVariables',records=rows,
        optimizer_UI_metadata_retained_but_not_interpreted=True)


def scalar_consistency(records,*,quantities):
    """Additional native-readback gate, all six positive-W scalar pairs, no floor."""
    names=['cached_final','resident_pre_save','fresh_reopen','direct_common_100MHz']
    errors=[];values={};pairs=[]
    if not isinstance(records,list)or [v.get('name')for v in records]!=names:
        return dict(accepted=False,errors=['Exact four-scalar source roster required'],records=records,pairs=[],gate=.01,
            selected_value=False,invented_floor=False)
    for row in records:
        try:
            value=quantities.parse_quantity(row.get('value'),dimension='power')
            require(value is not None and value[0]>0,'Positive finite explicit native-W scalar required')
            actual=value[0]*value[3]
            require(quantities.finite_numeric(actual)and actual>0,'Native scalar conversion underflow/overflow')
            context=row.get('context',{})
            require(set(context)=={'Freq','Phase','postCoaxP1','postCoaxP2','IncludePortPostProcessing'},
                'Complete exact native common-source context required')
            require(context['IncludePortPostProcessing']is True
                and quantities.quantities_equal('100MHz',context['Freq'],dimension='frequency',allow_unit_conversion=True)
                and rf_equal('0deg',context['Phase'],dimension='angle',quantities=quantities)
                and all(rf_equal('0.5W',context[k],dimension='power',quantities=quantities)
                    for k in ['postCoaxP1','postCoaxP2'])
                and row.get('actual_source_and_unit_evidence')is not None,
                'Native common frequency/phase/PP/postprocessing/evidence context differs')
            values[row['name']]=actual
        except (ValueError,KeyError,TypeError)as error:errors.append(dict(name=row['name'],error=str(error)))
    if len(values)==4:
        for i,left in enumerate(names):
            for right in names[i+1:]:
                a,b=values[left],values[right];relative=abs(a-b)/max(abs(a),abs(b))
                pairs.append(dict(left=left,right=right,left_w=a,right_w=b,
                    relative_max_normalized_difference=relative,accepted=relative<=.01))
    return dict(schema='metaclaw.coax-lf-native-scalar-consistency/1',accepted=not errors and len(pairs)==6
        and all(v['accepted']for v in pairs),errors=errors,records=records,pairs=pairs,gate=.01,
        selected_value=False,invented_floor=False,physical_qualified=False,
        independent_matrix_1percent_and_model_3percent_gates_still_required=True)
