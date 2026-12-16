// Position-independent EL0 program. Both instances use the same virtual
// stack address and must retain different values across timer interrupts.
.section .user, "ax"
    sub     sp, sp, #16
    mov     x0, sp
    mov     x8, #{pid}
    svc     #0
    cbnz    x0, failed
    ldp     x20, x21, [sp]

    mov     x8, #{time}
    svc     #0
    mov     x19, x0
1:  svc     #0
    cmp     x0, x19
    b.eq    1b

    ldp     x0, x1, [sp], #16
    cmp     x0, x20
    b.ne    failed
    cmp     x1, x21
    b.ne    failed

    // Check bounds on both syscall directions and reject an unknown call.
    sub     x0, sp, #8
    mov     x8, #{pid}
    svc     #0
    cmn     x0, #{invalid}
    b.ne    failed
    mov     x0, #0x80000
    mov     x1, #1
    mov     x8, #{write}
    svc     #0
    cmn     x0, #{invalid}
    b.ne    failed
    mov     x8, #-1
    svc     #0
    cmn     x0, #{unsupported}
    b.ne    failed

    adr     x0, message
    mov     x1, #message_len
    mov     x8, #{write}
    svc     #0
    cmp     x0, x1
    b.ne    failed
    mov     x8, #{exit}
    svc     #0
failed:
    brk     #0

message:
    .ascii "Hello from D3OS EL0!\r\n"
    .equ message_len, . - message
