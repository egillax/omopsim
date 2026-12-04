// Forward R routine registration from C (`R_init_omopsimR`) to Rust (`R_init_omopsim_r_extendr`)
// so the linker retains the static library and R finds the exact Package symbol.

void R_init_omopsim_r_extendr(void *dll);
void register_extendr_panic_hook(void);

void R_init_omopsimR(void *dll) {
    register_extendr_panic_hook();
    R_init_omopsim_r_extendr(dll);
}
