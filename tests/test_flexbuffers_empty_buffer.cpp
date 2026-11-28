// Regression test for FlexbuffersBackend::readData("<buffer>") on an unused
// builder: it must fail with a named error instead of crashing (SIGSEGV in
// flexbuffers::Builder::Finish() reading an empty builder stack). This state
// is reached when the HLI put() of an empty/undefined IDS quits before
// writing anything ("IDS ... is found to be EMPTY ... PUT quits with no
// action"), then serialize() still reads back the <buffer>.
//
// The second case guards the regular path: a small write followed by
// reading <buffer> back must keep working and carry the protocol byte.

#include <al_lowlevel.h>
#include <al_defs.h>

#include <cstdio>
#include <cstdlib>

static int check(const char *what, int cond) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", what);
        return 1;
    }
    return 0;
}

int main()
{
    int ret = 0;
    al_status_t st;

    // (1) unused serialization backend: reading <buffer> must be a clean refusal
    {
        int pctx = 0;
        st = al_begin_dataentry_action("imas:flexbuffers?path=/", CREATE_PULSE, &pctx);
        ret |= check("begin dataentry action", st.code == 0 && pctx != 0);
        if (pctx != 0) {
            int dt = CHAR_DATA;
            int dim = 1;
            int size = 0;
            st = al_read_data(pctx, "<buffer>", "", (void **)nullptr,
                              dt, dim, &size);
            ret |= check("reading <buffer> of an unused serialization backend fails cleanly",
                          st.code != 0);
            st = al_close_pulse(pctx, CLOSE_PULSE);
            ret |= check("close pulse", st.code == 0);
        }
    }

    // (2) regular path still works: write a scalar, then read <buffer> back
    {
        int pctx = 0;
        st = al_begin_dataentry_action("imas:flexbuffers?path=/", CREATE_PULSE, &pctx);
        ret |= check("begin dataentry action (2)", st.code == 0 && pctx != 0);
        if (pctx != 0) {
            int opctx = 0;
            st = al_begin_global_action(pctx, "test_ids", "", WRITE_OP, &opctx);
            ret |= check("begin global action", st.code == 0 && opctx != 0);
            if (opctx != 0) {
                int value = 42;
                st = al_write_data(opctx, "answer", "", &value, INTEGER_DATA, 0, (int *)nullptr);
                ret |= check("write scalar", st.code == 0);
                st = al_end_action(opctx);
                ret |= check("end action", st.code == 0);
            }
            void *data = nullptr;
            int dt = CHAR_DATA;
            int dim = 1;
            int size = 0;
            st = al_read_data(pctx, "<buffer>", "", &data, dt, dim, &size);
            ret |= check("reading <buffer> of a used backend succeeds",
                          st.code == 0 && data != nullptr);
            if (data != nullptr) {
                ret |= check("protocol byte present",
                             ((unsigned char *)data)[0]
                               == (unsigned char)FLEXBUFFERS_SERIALIZER_PROTOCOL);
                std::free(data);
            }
            st = al_close_pulse(pctx, CLOSE_PULSE);
            ret |= check("close pulse (2)", st.code == 0);
        }
    }

    if (ret == 0) {
        printf("OK flexbuffers empty-buffer regression\n");
    }
    return ret;
}
