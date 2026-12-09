/* Narrow MetaClaw embedding of SciPy 1.17.1's SuperLU 6.0.1.
 * The numerical vendor sources and their license remain separate. No Python.
 * All library allocations belong to one arena, with a hard native-allocation
 * limit. Abort longjmps stay entirely inside this C frame (never over Rust).
 */
#include <stdint.h>
#include <stddef.h>
#include <setjmp.h>
#include <limits.h>
#include <math.h>
#include "slu_zdefs.h"

typedef union Allocation Allocation;
typedef struct Owner Owner;
union Allocation {
    struct { Allocation *previous, *next; Owner *owner; size_t bytes; } item;
    /* All SuperLU allocations hold double, complex-double, int or pointers.
       This preserves their required alignment on supported native targets. */
    long double alignment;
};
typedef struct {
    uint64_t allocated_bytes, peak_allocated_bytes, allocation_count, used_nnz;
    uint64_t released_bytes, remaining_allocations;
} McSuperluReport;
struct Owner {
    Allocation *head;
    size_t allocated, peak, count, live, limit;
    int n, *perm_r, *perm_c;
    SuperMatrix L, U;
    jmp_buf jump;
    int jump_active, failed;
    char error[256];
};
#ifdef _MSC_VER
static __declspec(thread) Owner *active;
#else
static _Thread_local Owner *active;
#endif
/* Public Rust owner serializes all entrypoints, including destruction. */
static uint64_t owners;

static void report(Owner *o, McSuperluReport *r) {
    if (!r) return;
    memset(r, 0, sizeof(*r));
    r->allocated_bytes=o->allocated; r->peak_allocated_bytes=o->peak;
    r->allocation_count=o->count; r->remaining_allocations=o->live;
    if(o->L.Store && o->U.Store && !o->failed)
        r->used_nnz=(uint64_t)((SCformat*)o->L.Store)->nnz+(uint64_t)((NCformat*)o->U.Store)->nnz;
}
static void release_all(Owner *o) {
    while(o->head) {
        Allocation *p=o->head;
        o->head=p->item.next;
        free(p);
    }
    o->allocated=0;o->live=0;
}
void metaclaw_superlu_abort(char *message) {
    if(active && active->jump_active) {
        active->failed=1;
        snprintf(active->error,sizeof(active->error),"%s",message?message:"SuperLU abort");
        longjmp(active->jump,1);
    }
    /* This is unreachable through the private Rust ABI. */
    abort();
}
void *metaclaw_superlu_malloc(size_t size) {
    if(!active || !active->jump_active) abort();
    if(size==0)size=1;
    if(size>SIZE_MAX-sizeof(Allocation) || size+sizeof(Allocation)>active->limit-active->allocated)
        metaclaw_superlu_abort("SuperLU native allocation limit exceeded");
    Allocation *p=(Allocation*)malloc(sizeof(Allocation)+size);
    if(!p)metaclaw_superlu_abort("SuperLU native allocation failed");
    p->item.previous=NULL;p->item.next=active->head;p->item.owner=active;p->item.bytes=size+sizeof(Allocation);
    if(active->head)active->head->item.previous=p;
    active->head=p;active->allocated+=p->item.bytes;
    if(active->allocated>active->peak)active->peak=active->allocated;
    ++active->count;++active->live;
    return p+1;
}
void metaclaw_superlu_free(void *pointer) {
    if(!pointer)return;
    Allocation *p=((Allocation*)pointer)-1;Owner *o=p->item.owner;
    if(o!=active)metaclaw_superlu_abort("SuperLU allocation owner mismatch");
    if(p->item.previous)p->item.previous->item.next=p->item.next;else o->head=p->item.next;
    if(p->item.next)p->item.next->item.previous=p->item.previous;
    o->allocated-=p->item.bytes;--o->live;free(p);
}
static int fail(Owner *o,void **output,McSuperluReport *r,char *error,size_t capacity) {
    if(error && capacity)snprintf(error,capacity,"%s",o->error[0]?o->error:"SuperLU failure");
    report(o,r);if(r){r->released_bytes=o->allocated;r->remaining_allocations=0;r->allocated_bytes=0;}
    release_all(o);o->jump_active=0;active=NULL;free(o);--owners;
    if(output)*output=NULL;
    return 1;
}
int metaclaw_superlu_factor(int n,int nnz,doublecomplex *values,int *rows,int *columns,
    double fill,double pivot,uint64_t limit,void **output,McSuperluReport *r,char *error,size_t capacity) {
    if(!output || !r || !error || capacity<2 || n<1 || nnz<1 || !values || !rows || !columns || limit>SIZE_MAX || active) return 2;
    *output=NULL;memset(r,0,sizeof(*r));error[0]=0;
    if(limit<sizeof(Owner)){snprintf(error,capacity,"SuperLU native allocation limit exceeded by owner");return 1;}
    Owner *o=(Owner*)calloc(1,sizeof(Owner));
    if(!o){snprintf(error,capacity,"SuperLU owner allocation failed");return 1;}
    ++owners;o->n=n;o->limit=(size_t)limit;
    o->allocated=o->peak=sizeof(Owner);o->count=o->live=1;
    active=o;o->jump_active=1;
    if(setjmp(o->jump))return fail(o,output,r,error,capacity);
    SuperMatrix a={0},ac={0};SuperLUStat_t stat={0};GlobalLU_t glu={0};superlu_options_t options;
    ilu_set_default_options(&options);
    options.ILU_DropTol=1e-5;options.ILU_FillFactor=fill;options.DiagPivotThresh=pivot;options.ColPerm=COLAMD;
    int *etree=intMalloc(n);o->perm_r=intMalloc(n);o->perm_c=intMalloc(n);
    StatInit(&stat);
    zCreate_CompCol_Matrix(&a,n,n,nnz,values,rows,columns,SLU_NC,SLU_Z,SLU_GE);
    get_perm_c(options.ColPerm,&a,o->perm_c);
    sp_preorder(&options,&a,o->perm_c,etree,&ac);
    int info=0;
    zgsitrf(&options,&ac,sp_ienv(2),sp_ienv(1),etree,NULL,0,o->perm_c,o->perm_r,&o->L,&o->U,&glu,&stat,&info);
    if(info) {
        snprintf(o->error,sizeof(o->error),"SuperLU ILU failed with info=%d",info);o->failed=1;
        return fail(o,output,r,error,capacity);
    }
    SUPERLU_FREE(etree);Destroy_CompCol_Permuted(&ac);Destroy_SuperMatrix_Store(&a);StatFree(&stat);
    report(o,r);o->jump_active=0;active=NULL;*output=o;return 0;
}
int metaclaw_superlu_solve(void *handle,doublecomplex *rhs,int n,McSuperluReport *r,char *error,size_t capacity) {
    Owner *o=(Owner*)handle;
    if(!o || !rhs || n!=o->n || !r || !error || capacity<2 || active || o->failed)return 2;
    active=o;o->jump_active=1;error[0]=0;
    /* A solve failure quarantines the handle; Rust must explicitly close it.
       The arena keeps all partial scratch until that close, never an unknown
       successful inverse. */
    if(setjmp(o->jump)) {report(o,r);snprintf(error,capacity,"%s",o->error);o->jump_active=0;active=NULL;return 1;}
    SuperMatrix b={0};SuperLUStat_t stat={0};int info=0;
    StatInit(&stat);zCreate_Dense_Matrix(&b,n,1,rhs,n,SLU_DN,SLU_Z,SLU_GE);
    zgstrs(NOTRANS,&o->L,&o->U,o->perm_c,o->perm_r,&b,&stat,&info);
    Destroy_SuperMatrix_Store(&b);StatFree(&stat);
    report(o,r);o->jump_active=0;active=NULL;
    if(info){o->failed=1;snprintf(error,capacity,"SuperLU inverse failed info=%d",info);return 1;}
    return 0;
}
int metaclaw_superlu_permutations(void *handle,int *rows,int *columns,int n) {
    Owner *o=(Owner*)handle;if(!o || !rows || !columns || n!=o->n || o->failed)return 1;
    memcpy(rows,o->perm_r,sizeof(int)*n);memcpy(columns,o->perm_c,sizeof(int)*n);return 0;
}
int metaclaw_superlu_close(void *handle,McSuperluReport *r) {
    Owner *o=(Owner*)handle;if(!o || !r || active)return 1;
    report(o,r);r->released_bytes=o->allocated;r->remaining_allocations=0;r->allocated_bytes=0;
    release_all(o);free(o);--owners;return 0;
}
uint64_t metaclaw_superlu_live_owners(void) {return owners;}
uint32_t metaclaw_superlu_abi(void) {return 0x00060101;}
