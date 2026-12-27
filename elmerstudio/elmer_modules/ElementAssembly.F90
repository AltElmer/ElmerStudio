! SPDX-License-Identifier: GPL-2.0-or-later
! Part of Elmer Studio (https://github.com/AltElmer/ElmerStudio); AltElmer/elmer-portable ships a copy with Elmer.
!
!> Assembles and solves a model whose element matrices come from a file.
!>
!> Elmer's own structural solvers each handle one kind of element: solids, shells or beams.  This solver takes the matrices
!> of any mixture of elements, together with a map that gives every displacement as a linear combination of the unknowns
!> plus a constant.  Supports, coupled displacements, constraint equations, rigid regions and offsets are all such maps,
!> so they hold exactly and the matrix stays symmetric.
!>
!> The solver works on two binary stream files (4-byte integers, 8-byte reals), named by the keywords "Assembly File" and
!> "Result File".
!>
!> Assembly File:
!>   header(8)    magic 20261224, displacements nd, unknowns n, map entries nm, groups ng, wanted modes (0: static),
!>                largest number of modes to ask for, kind (0: static or modal, 1: buckling, 2: harmonic, 3: transient,
!>                4: static with several loads)
!>   ptr(nd+1), col(nm), coef(nm), const(nd)      displacement i = sum coef(k)*x(col(k)) + const(i), k = ptr(i)..ptr(i+1)-1
!>   load(nd)
!>   per group:   ne, m, more, 0; dofs(m,ne); K(m,m,ne); and more matrices of that size when more has the bit
!>                1: M, the mass, or in buckling the stress stiffness with the sign turned
!>                2: C, the damping       4: H, the imaginary stiffness of structural damping
!>   kinds 2 to 4 then have ns, np, 0, 0: steps (frequencies, time steps, loads) and patterns; load(nd,np); const(nd,np)
!>                (these take the place of load and const above), and
!>     harmonic:  omega(ns); factor(np,ns), its imaginary part (np,ns): the load is the sum of patterns times factors
!>     transient: dt, gamma, beta, alpha_f, alpha_m; factor(np,0:ns); write(ns) as integers; u(nd), v(nd), a(nd) at the start
!>     several:   factor(np,ns)
!>
!> Result File:
!>   static:      1, 1; displacements(nd)
!>   modal:       2, number of modes; for each: eigenvalue, displacements(nd)
!>   buckling:    3, number of modes; for each: load factor, displacements(nd)
!>   harmonic:    4, ns; for each: real part(nd), imaginary part(nd)
!>   transient:   5, number of steps written; for each: u(nd), v(nd), a(nd)
!>   several:     6, ns; for each: displacements(nd)
SUBROUTINE ElementAssemblySolver( Model, Solver, dt, Transient )
  USE DefUtils
  USE DirectSolve
  USE EigenSolve
  USE IterSolve
  IMPLICIT NONE
  TYPE(Model_t) :: Model
  TYPE(Solver_t) :: Solver
  REAL(KIND=dp) :: dt
  LOGICAL :: Transient

  TYPE Group_t
    INTEGER :: ne, m, mass
    INTEGER, ALLOCATABLE :: dofs(:,:)
    REAL(KIND=dp), ALLOCATABLE :: K(:,:,:), M_(:,:,:), C_(:,:,:), H_(:,:,:)
  END TYPE Group_t

  CHARACTER(*), PARAMETER :: Caller = 'ElementAssembly'
  INTEGER, PARAMETER :: Magic = 20261224, Few = 200, Many = 20000
  TYPE(Group_t), ALLOCATABLE :: g(:)
  TYPE(Matrix_t), POINTER :: A
  TYPE(ValueList_t), POINTER :: Params
  INTEGER :: head(8), nd, n, nm, ng, wanted, ask, kind_, ns, np, i, j, u, ios
  INTEGER, ALLOCATABLE :: ptr(:), col(:)
  REAL(KIND=dp), ALLOCATABLE :: coef(:), const(:), load(:), b(:), x(:), Kval(:), lam(:), vec(:,:)
  REAL(KIND=dp), ALLOCATABLE :: Cval(:), Hval(:), loads(:,:), consts(:,:), factor(:,:), factor2(:,:), omega(:), scal(:)
  REAL(KIND=dp), ALLOCATABLE :: u0(:), v0(:), a0(:)
  REAL(KIND=dp) :: rule(5)
  INTEGER, ALLOCATABLE :: keep_(:)
  CHARACTER(:), ALLOCATABLE :: infile, outfile
  LOGICAL :: Found

  Params => GetSolverParams()
  infile = ListGetString( Params, 'Assembly File', Found )
  IF ( .NOT. Found ) infile = 'assembly.bin'
  outfile = ListGetString( Params, 'Result File', Found )
  IF ( .NOT. Found ) outfile = 'solution.bin'

  OPEN( NEWUNIT=u, FILE=infile, ACCESS='STREAM', FORM='UNFORMATTED', STATUS='OLD', ACTION='READ', IOSTAT=ios )
  IF ( ios /= 0 ) CALL Fatal( Caller, 'Cannot open the assembly file: '//infile )
  READ( u, IOSTAT=ios ) head
  IF ( ios /= 0 .OR. head(1) /= Magic ) CALL Fatal( Caller, 'Not an assembly file: '//infile )
  nd = head(2); n = head(3); nm = head(4); ng = head(5); wanted = head(6); ask = head(7); kind_ = head(8)
  IF ( kind_ < 0 .OR. kind_ > 4 ) CALL Fatal( Caller, 'This module is older than the assembly file' )
  ALLOCATE( ptr(nd+1), col(nm), coef(nm), const(nd), load(nd), g(ng) )
  READ( u, IOSTAT=ios ) ptr, col, coef, const, load
  IF ( ios /= 0 ) CALL Fatal( Caller, 'The assembly file ends early' )
  IF ( ptr(1) /= 1 .OR. ptr(nd+1) /= nm+1 .OR. ANY( ptr(2:) < ptr(:nd) ) ) CALL Fatal( Caller, 'The map is inconsistent' )
  IF ( nm > 0 ) THEN
    IF ( MINVAL(col) < 1 .OR. MAXVAL(col) > n ) CALL Fatal( Caller, 'The map refers to an unknown that does not exist' )
  END IF
  DO i = 1, ng
    READ( u, IOSTAT=ios ) g(i) % ne, g(i) % m, g(i) % mass, j
    IF ( ios /= 0 ) CALL Fatal( Caller, 'The assembly file ends early' )
    ALLOCATE( g(i) % dofs(g(i) % m, g(i) % ne), g(i) % K(g(i) % m, g(i) % m, g(i) % ne) )
    READ( u, IOSTAT=ios ) g(i) % dofs, g(i) % K
    IF ( ios == 0 .AND. BTEST( g(i) % mass, 0 ) ) THEN
      ALLOCATE( g(i) % M_(g(i) % m, g(i) % m, g(i) % ne) )
      READ( u, IOSTAT=ios ) g(i) % M_
    END IF
    IF ( ios == 0 .AND. BTEST( g(i) % mass, 1 ) ) THEN
      ALLOCATE( g(i) % C_(g(i) % m, g(i) % m, g(i) % ne) )
      READ( u, IOSTAT=ios ) g(i) % C_
    END IF
    IF ( ios == 0 .AND. BTEST( g(i) % mass, 2 ) ) THEN
      ALLOCATE( g(i) % H_(g(i) % m, g(i) % m, g(i) % ne) )
      READ( u, IOSTAT=ios ) g(i) % H_
    END IF
    IF ( ios /= 0 ) CALL Fatal( Caller, 'The assembly file ends early' )
    IF ( MINVAL(g(i) % dofs) < 1 .OR. MAXVAL(g(i) % dofs) > nd ) &
        CALL Fatal( Caller, 'An element refers to a displacement that does not exist' )
  END DO
  IF ( kind_ >= 2 ) THEN
    READ( u, IOSTAT=ios ) ns, np, i, j
    IF ( ios /= 0 ) CALL Fatal( Caller, 'The assembly file ends early' )
    ALLOCATE( loads(nd,np), consts(nd,np), factor(np,0:ns), factor2(np,ns), omega(ns), keep_(ns), u0(nd), v0(nd), a0(nd) )
    factor = 0.0_dp; factor2 = 0.0_dp
    READ( u, IOSTAT=ios ) loads, consts
    IF ( ios == 0 .AND. kind_ == 2 ) READ( u, IOSTAT=ios ) omega, factor(:,1:ns), factor2
    IF ( ios == 0 .AND. kind_ == 3 ) READ( u, IOSTAT=ios ) rule, factor, keep_, u0, v0, a0
    IF ( ios == 0 .AND. kind_ == 4 ) READ( u, IOSTAT=ios ) factor(:,1:ns)
    IF ( ios /= 0 ) CALL Fatal( Caller, 'The assembly file ends early' )
    const = 0.0_dp                                     ! the patterns have it
  END IF
  CLOSE( u )
  CALL Info( Caller, 'Displacements: '//I2S(nd)//', unknowns: '//I2S(n)//', groups of elements: '//I2S(ng), Level=4 )

  CALL ListAddString( Params, 'Linear System Solver', 'direct' )
  IF ( .NOT. ListCheckPresent( Params, 'Linear System Direct Method' ) ) &
      CALL ListAddString( Params, 'Linear System Direct Method', 'umfpack' )

  OPEN( NEWUNIT=u, FILE=outfile, ACCESS='STREAM', FORM='UNFORMATTED', STATUS='REPLACE', ACTION='WRITE', IOSTAT=ios )
  IF ( ios /= 0 ) CALL Fatal( Caller, 'Cannot write the result file: '//outfile )

  ALLOCATE( b(n), x(n) )
  b = 0.0_dp; x = 0.0_dp
  DO i = 1, nd
    DO j = ptr(i), ptr(i+1)-1
      b(col(j)) = b(col(j)) + coef(j) * load(i)
    END DO
  END DO
  IF ( n > 0 ) CALL Assemble()

  IF ( kind_ == 1 ) THEN
    IF ( n == 0 ) CALL Fatal( Caller, 'Nothing can move' )
    CALL Buckling()
    WRITE( u ) 3, SIZE(lam)
    DO i = 1, SIZE(lam)
      WRITE( u ) lam(i), Spread_( vec(:,i), .FALSE. )
    END DO
  ELSE IF ( kind_ == 2 ) THEN
    CALL Harmonic()
  ELSE IF ( kind_ == 3 ) THEN
    CALL TimeSteps()
  ELSE IF ( kind_ == 4 ) THEN
    CALL Several()
  ELSE IF ( wanted == 0 ) THEN
    IF ( n > 0 ) CALL Static()
    WRITE( u ) 1, 1, Spread_( x, .TRUE. )
  ELSE
    ALLOCATE( Kval(SIZE(A % Values)) )
    Kval = A % Values
    CALL Modes()
    WRITE( u ) 2, SIZE(lam)
    DO i = 1, SIZE(lam)
      WRITE( u ) lam(i), Spread_( vec(:,i), .FALSE. )
    END DO
  END IF
  CLOSE( u )
  CALL Info( Caller, 'Results written to '//outfile, Level=4 )

CONTAINS

  SUBROUTINE Factorized( new )
    LOGICAL :: new
    CALL ListAddLogical( Params, 'Linear System Refactorize', new )
    CALL ListAddLogical( Params, 'Linear System Free Factorization', .FALSE. )
  END SUBROUTINE Factorized

  !> Solves the scaled system.  Conjugate gradients are tried first in a large model, where factors take minutes; they are
  !> only kept when what is left of the equilibrium is as small as after a direct solution.
  SUBROUTINE Static()
    REAL(KIND=dp), ALLOCATABLE :: s(:), r(:), dx(:)
    REAL(KIND=dp) :: left
    INTEGER :: i, k
    ALLOCATE( s(n), r(n), dx(n) )
    s = A % Values(A % Diag)
    WHERE ( s > 0.0_dp )
      s = 1.0_dp / SQRT( s )
    ELSEWHERE
      s = 1.0_dp
    END WHERE
    DO i = 1, n
      DO k = A % Rows(i), A % Rows(i+1)-1
        A % Values(k) = A % Values(k) * s(i) * s(A % Cols(k))
      END DO
    END DO
    b = b * s
    IF ( n > Many .AND. ANY( b /= 0.0_dp ) ) THEN
      CALL ListAddString( Params, 'Linear System Iterative Method', 'cg' )
      CALL ListAddString( Params, 'Linear System Preconditioning', 'ilu0' )
      CALL ListAddInteger( Params, 'Linear System Max Iterations', 600 )
      CALL ListAddInteger( Params, 'Linear System Residual Output', 100 )
      CALL ListAddConstReal( Params, 'Linear System Convergence Tolerance', 1.0e-10_dp )
      CALL ListAddLogical( Params, 'Linear System Abort Not Converged', .FALSE. )
      A % rhs = b
      CALL IterSolver( A, x, b, Solver )
      CALL Multiply( A % Values, x, r )
      left = SQRT( SUM( (b-r)**2 ) / SUM( b**2 ) )
      IF ( left < 1.0e-8_dp ) THEN
        x = x * s
        RETURN
      END IF
      CALL Info( Caller, 'The iterations did not converge; solving with factors instead', Level=4 )
      x = 0.0_dp
    END IF
    CALL Factorized( .TRUE. )
    CALL DirectSolver( A, x, b, Solver )
    CALL Factorized( .FALSE. )                       ! one step of refinement with the same factors
    CALL Multiply( A % Values, x, r )
    r = b - r; dx = 0.0_dp
    CALL DirectSolver( A, dx, r, Solver )
    IF ( ALL( ABS(dx) <= 1.0e-3_dp * MAXVAL(ABS(x)) ) ) x = x + dx
    x = x * s
  END SUBROUTINE Static

  !> The matrix with ones on its diagonal, for one factorization and any number of right-hand sides.
  SUBROUTINE Prepare()
    INTEGER :: i, k
    IF ( .NOT. ALLOCATED(scal) ) ALLOCATE( scal(n) )
    DO i = 1, n
      scal(i) = 1.0_dp
      IF ( A % Values(A % Diag(i)) > 0.0_dp ) scal(i) = 1.0_dp / SQRT( A % Values(A % Diag(i)) )
    END DO
    DO i = 1, n
      DO k = A % Rows(i), A % Rows(i+1)-1
        A % Values(k) = A % Values(k) * scal(i) * scal(A % Cols(k))
      END DO
    END DO
    CALL Factorized( .TRUE. )
  END SUBROUTINE Prepare

  !> Solves with the matrix of Prepare; *polish* adds a step of refinement.
  SUBROUTINE Resolve( rhs, y, polish )
    REAL(KIND=dp) :: rhs(:), y(:)
    LOGICAL :: polish
    REAL(KIND=dp), ALLOCATABLE :: r(:), dy(:)
    ALLOCATE( r(n), dy(n) )
    r = rhs * scal; y = 0.0_dp
    IF ( ANY( r /= 0.0_dp ) ) THEN
      CALL DirectSolver( A, y, r, Solver )
      CALL Factorized( .FALSE. )
      IF ( polish ) THEN
        CALL Multiply( A % Values, y, dy )
        r = rhs * scal - dy; dy = 0.0_dp
        CALL DirectSolver( A, dy, r, Solver )
        IF ( ALL( ABS(dy) <= 1.0e-3_dp * MAXVAL(ABS(y)) ) ) y = y + dy
      END IF
    END IF
    y = y * scal
  END SUBROUTINE Resolve

  !> What the matrices K (1), M (2), C (3) or H (4) of all elements make of displacements.
  FUNCTION ElementTimes( which, d ) RESULT( f )
    INTEGER :: which
    REAL(KIND=dp) :: d(:), f(nd)
    REAL(KIND=dp), ALLOCATABLE :: part(:)
    INTEGER :: ig, e, k
    f = 0.0_dp
    IF ( ALL( d == 0.0_dp ) ) RETURN
    DO ig = 1, ng
      IF ( which == 2 .AND. .NOT. ALLOCATED( g(ig) % M_ ) ) CYCLE
      IF ( which == 3 .AND. .NOT. ALLOCATED( g(ig) % C_ ) ) CYCLE
      IF ( which == 4 .AND. .NOT. ALLOCATED( g(ig) % H_ ) ) CYCLE
      DO e = 1, g(ig) % ne
        SELECT CASE( which )
        CASE( 1 ); part = MATMUL( g(ig) % K(:,:,e), d(g(ig) % dofs(:,e)) )
        CASE( 2 ); part = MATMUL( g(ig) % M_(:,:,e), d(g(ig) % dofs(:,e)) )
        CASE( 3 ); part = MATMUL( g(ig) % C_(:,:,e), d(g(ig) % dofs(:,e)) )
        CASE( 4 ); part = MATMUL( g(ig) % H_(:,:,e), d(g(ig) % dofs(:,e)) )
        END SELECT
        DO k = 1, g(ig) % m
          f(g(ig) % dofs(k,e)) = f(g(ig) % dofs(k,e)) + part(k)
        END DO
      END DO
    END DO
  END FUNCTION ElementTimes

  !> Forces on all displacements as forces on the unknowns.
  FUNCTION Gather( f ) RESULT( r )
    REAL(KIND=dp) :: f(:), r(n)
    INTEGER :: i, k
    r = 0.0_dp
    DO i = 1, nd
      DO k = ptr(i), ptr(i+1)-1
        r(col(k)) = r(col(k)) + coef(k) * f(i)
      END DO
    END DO
  END FUNCTION Gather

  SUBROUTINE Several()
    REAL(KIND=dp) :: c(nd), y(n)
    INTEGER :: k
    IF ( n > 0 ) CALL Prepare()
    WRITE( u ) 6, ns
    DO k = 1, ns
      c = MATMUL( consts, factor(:,k) )
      y = 0.0_dp
      IF ( n > 0 ) CALL Resolve( Gather( MATMUL( loads, factor(:,k) ) - ElementTimes( 1, c ) ), y, .TRUE. )
      WRITE( u ) Spread_( y, .FALSE. ) + c
    END DO
  END SUBROUTINE Several

  !> Newmark's method, or the generalized alpha method: one factorization for all steps of the same length.  Displacements that
  !> are given move with the same rule, so that their inertia and damping count.
  SUBROUTINE TimeSteps()
    REAL(KIND=dp), ALLOCATABLE :: c(:), f0(:), f1(:), y(:), un(:), an(:), vn(:)
    REAL(KIND=dp) :: dt, c0, c1, c2, c3, c4, c5, af, am
    INTEGER :: k
    dt = rule(1); af = rule(4); am = rule(5)
    c0 = 1 / ( rule(3)*dt**2 ); c1 = rule(2) / ( rule(3)*dt ); c2 = 1 / ( rule(3)*dt )
    c3 = 1 / ( 2*rule(3) ) - 1; c4 = rule(2) / rule(3) - 1; c5 = dt/2 * ( rule(2)/rule(3) - 2 )
    ALLOCATE( c(nd), f0(nd), f1(nd), y(n), un(nd), an(nd), vn(nd) )
    IF ( n > 0 ) THEN
      A % Values = ( 1 - af ) * A % Values
      IF ( ASSOCIATED( A % MassValues ) ) A % Values = A % Values + ( 1 - am ) * c0 * A % MassValues
      IF ( ALLOCATED( Cval ) ) A % Values = A % Values + ( 1 - af ) * c1 * Cval
      CALL Prepare()
    END IF
    WRITE( u ) 5, COUNT( keep_ /= 0 )
    f0 = MATMUL( loads, factor(:,0) )
    y = 0.0_dp
    DO k = 1, ns
      f1 = MATMUL( loads, factor(:,k) )
      c = MATMUL( consts, factor(:,k) )
      IF ( n > 0 ) CALL Resolve( Gather( ( 1 - af ) * f1 + af * f0 &
          - ElementTimes( 2, ( 1 - am ) * ( c0*(c-u0) - c2*v0 - c3*a0 ) + am*a0 ) &
          - ElementTimes( 3, ( 1 - af ) * ( c1*(c-u0) - c4*v0 - c5*a0 ) + af*v0 ) &
          - ElementTimes( 1, ( 1 - af ) * c + af * u0 ) ), y, .FALSE. )
      un = Spread_( y, .FALSE. ) + c
      an = c0*(un-u0) - c2*v0 - c3*a0
      vn = c1*(un-u0) - c4*v0 - c5*a0
      u0 = un; v0 = vn; a0 = an; f0 = f1
      IF ( keep_(k) /= 0 ) WRITE( u ) u0, v0, a0
    END DO
  END SUBROUTINE TimeSteps

  !> The steady response to loads that swing.  Without damping the matrix is real; with it, real and imaginary parts are solved
  !> together as one real system of twice the size.
  SUBROUTINE Harmonic()
    TYPE(Matrix_t), POINTER :: Z
    REAL(KIND=dp), ALLOCATABLE :: cr(:), ci(:), fr(:), fi(:), re(:), im(:), rhs(:), y(:), r(:)
    REAL(KIND=dp) :: w, p, q
    LOGICAL :: damped, massive
    INTEGER :: k, i, j, l
    massive = .FALSE.
    IF ( n > 0 ) massive = ASSOCIATED( A % MassValues )
    damped = ALLOCATED( Cval ) .OR. ALLOCATED( Hval )
    ALLOCATE( cr(nd), ci(nd), fr(nd), fi(nd), re(n), im(n) )
    IF ( n > 0 ) THEN
      ALLOCATE( Kval(SIZE(A % Values)) )
      Kval = A % Values
      IF ( damped ) CALL Doubled( Z )
    END IF
    WRITE( u ) 4, ns
    DO k = 1, ns
      w = omega(k)
      cr = MATMUL( consts, factor(:,k) ); ci = MATMUL( consts, factor2(:,k) )
      fr = MATMUL( loads, factor(:,k) ) - ElementTimes( 1, cr ) + w**2 * ElementTimes( 2, cr ) &
          + w * ElementTimes( 3, ci ) + ElementTimes( 4, ci )
      fi = MATMUL( loads, factor2(:,k) ) - ElementTimes( 1, ci ) + w**2 * ElementTimes( 2, ci ) &
          - w * ElementTimes( 3, cr ) - ElementTimes( 4, cr )
      re = Gather( fr ); im = Gather( fi )
      IF ( n > 0 .AND. .NOT. damped ) THEN
        A % Values = Kval
        IF ( massive ) A % Values = Kval - w**2 * A % MassValues
        CALL Prepare()
        ALLOCATE( rhs(n), y(n) )
        rhs = re; CALL Resolve( rhs, y, .TRUE. ); re = y
        rhs = im; CALL Resolve( rhs, y, .TRUE. ); im = y
        DEALLOCATE( rhs, y )
      ELSE IF ( n > 0 ) THEN
        DO i = 1, n
          DO j = A % Rows(i), A % Rows(i+1)-1
            p = Kval(j); q = 0.0_dp
            IF ( massive ) p = p - w**2 * A % MassValues(j)
            IF ( ALLOCATED( Cval ) ) q = q + w * Cval(j)
            IF ( ALLOCATED( Hval ) ) q = q + Hval(j)
            l = 2 * ( j - A % Rows(i) )
            Z % Values(Z % Rows(2*i-1)+l) = p; Z % Values(Z % Rows(2*i-1)+l+1) = -q
            Z % Values(Z % Rows(2*i)+l) = q;   Z % Values(Z % Rows(2*i)+l+1) = p
          END DO
        END DO
        ALLOCATE( rhs(2*n), y(2*n), r(2*n) )
        rhs(1::2) = re; rhs(2::2) = im; y = 0.0_dp
        CALL Factorized( .TRUE. )
        CALL DirectSolver( Z, y, rhs, Solver )
        CALL Factorized( .FALSE. )
        rhs(1::2) = re; rhs(2::2) = im
        DO i = 1, 2*n
          DO j = Z % Rows(i), Z % Rows(i+1)-1
            rhs(i) = rhs(i) - Z % Values(j) * y(Z % Cols(j))
          END DO
        END DO
        r = 0.0_dp
        CALL DirectSolver( Z, r, rhs, Solver )
        IF ( ALL( ABS(r) <= 1.0e-3_dp * MAXVAL(ABS(y)) ) ) y = y + r
        re = y(1::2); im = y(2::2)
        DEALLOCATE( rhs, y, r )
      END IF
      WRITE( u ) Spread_( re, .FALSE. ) + cr, Spread_( im, .FALSE. ) + ci
    END DO
  END SUBROUTINE Harmonic

  !> The places of a matrix with a block of 2 x 2 for every entry of A.
  SUBROUTINE Doubled( Z )
    TYPE(Matrix_t), POINTER :: Z
    INTEGER :: i, j, l, len
    Z => AllocateMatrix()
    Z % FORMAT = MATRIX_CRS
    Z % NumberOfRows = 2*n
    ALLOCATE( Z % Rows(2*n+1), Z % Diag(2*n), Z % rhs(2*n), Z % Cols(4*SIZE(A % Cols)), Z % Values(4*SIZE(A % Cols)) )
    Z % rhs = 0.0_dp; Z % Values = 0.0_dp
    Z % Rows(1) = 1
    DO i = 1, n
      len = 2 * ( A % Rows(i+1) - A % Rows(i) )
      Z % Rows(2*i) = Z % Rows(2*i-1) + len
      Z % Rows(2*i+1) = Z % Rows(2*i) + len
      DO j = A % Rows(i), A % Rows(i+1)-1
        l = 2 * ( j - A % Rows(i) )
        Z % Cols(Z % Rows(2*i-1)+l) = 2*A % Cols(j)-1; Z % Cols(Z % Rows(2*i-1)+l+1) = 2*A % Cols(j)
        Z % Cols(Z % Rows(2*i)+l) = 2*A % Cols(j)-1;   Z % Cols(Z % Rows(2*i)+l+1) = 2*A % Cols(j)
        IF ( A % Cols(j) == i ) THEN
          Z % Diag(2*i-1) = Z % Rows(2*i-1)+l; Z % Diag(2*i) = Z % Rows(2*i)+l+1
        END IF
      END DO
    END DO
    Z % Symmetric = .FALSE.
    Z % Lumped = .FALSE.
  END SUBROUTINE Doubled

  !> The load factors nearest to zero: K x = factor * G x, where G may have both signs.  A block Krylov space of inv(K) G, whose
  !> vectors are orthogonal with respect to K, grows until the wanted factors stand still.
  SUBROUTINE Buckling()
    REAL(KIND=dp), ALLOCATABLE :: V(:,:), KV(:,:), GV(:,:), H(:,:), d(:), Z(:,:), old(:), new(:), y(:), Ky(:), h1(:)
    REAL(KIND=dp) :: size_, first
    INTEGER, ALLOCATABLE :: order(:)
    INTEGER :: m, most, goal, next, i, j, k, l, start, block
    REAL(KIND=dp), PARAMETER :: Same = 1.0e-11_dp

    IF ( .NOT. ASSOCIATED( A % MassValues ) ) CALL Fatal( Caller, 'Buckling needs a stress in the elements' )
    IF ( ALL( A % MassValues == 0.0_dp ) ) CALL Fatal( Caller, 'Buckling needs a stress in the elements' )
    ALLOCATE( Kval(SIZE(A % Values)) )
    Kval = A % Values
    CALL Prepare()
    block = MIN( n, 6 )
    most = MIN( n, 800 )
    goal = MIN( most, MAX( 40, 5*ask + 3*block ) )
    ALLOCATE( V(n,goal), KV(n,goal), GV(n,goal), y(n), Ky(n) )
    m = 0; next = 0; start = 0; k = 0
    DO
      DO WHILE ( m < goal )
        IF ( start < block .OR. next >= m ) THEN                      ! a new direction to start from
          start = start + 1
          IF ( start > 50*block ) EXIT
          DO i = 1, n                                                 ! the same numbers in every run
            y(i) = SIN( REAL(i,dp) * ( 1.234567_dp + 0.7310585_dp*start ) + REAL(start,dp)**2 ) * scal(i)
          END DO
          CALL Multiply( A % MassValues, y, Ky )                      ! only what the stresses act on: no stiff directions
          CALL Resolve( Ky, y, .FALSE. )
          CALL Multiply( Kval, y, Ky )
        ELSE
          next = next + 1
          Ky = GV(:,next)
          CALL Resolve( Ky, y, .FALSE. )
          CALL Multiply( Kval, y, Ky )
        END IF
        first = SQRT( MAX( DOT_PRODUCT( y, Ky ), 0.0_dp ) )
        IF ( first <= 0.0_dp ) CYCLE
        DO l = 1, 3
          IF ( m > 0 ) THEN
            h1 = MATMUL( TRANSPOSE( KV(:,1:m) ), y )
            y = y - MATMUL( V(:,1:m), h1 )
            CALL Multiply( Kval, y, Ky )                              ! from y itself: a difference would keep the rounding errors
          END IF
        END DO
        size_ = SQRT( MAX( DOT_PRODUCT( y, Ky ), 0.0_dp ) )
        IF ( size_ <= 1.0e-8_dp * first ) CYCLE
        m = m + 1
        V(:,m) = y / size_
        KV(:,m) = Ky / size_
        CALL Multiply( A % MassValues, V(:,m), GV(:,m) )
      END DO
      H = MATMUL( TRANSPOSE( V(:,1:m) ), GV(:,1:m) )
      H = 0.5_dp * ( H + TRANSPOSE(H) )
      IF ( ALLOCATED(d) ) DEALLOCATE( d, Z )
      CALL SymmetricEigen( H, d, Z )
      order = [ (i, i=1,m) ]
      k = MIN( wanted, m )
      DO i = 1, k
        j = i - 1 + MAXLOC( ABS( d(order(i:)) ), DIM=1 )
        l = order(i); order(i) = order(j); order(j) = l
      END DO
      k = MIN( k, COUNT( ABS(d) > 1.0e-13_dp * MAXVAL(ABS(d)) ) )
      new = d(order(1:k))
      IF ( m >= most .OR. m < goal ) EXIT
      IF ( ALLOCATED(old) ) THEN
        IF ( SIZE(old) == SIZE(new) ) THEN
          IF ( ALL( ABS(new-old) <= Same * ABS(new(1)) + 1.0e-9_dp * ABS(new) ) ) EXIT
        END IF
      END IF
      old = new
      goal = MIN( most, goal + MAX( 12, goal/3 ) )
      CALL Longer( V, m, goal ); CALL Longer( KV, m, goal ); CALL Longer( GV, m, goal )
    END DO
    CALL Info( Caller, 'Buckling: '//I2S(m)//' directions', Level=4 )
    ALLOCATE( lam(k), vec(n,k) )
    DO i = 1, k
      lam(i) = 1.0_dp / d(order(i))
      vec(:,i) = MATMUL( V(:,1:m), Z(:,order(i)) )
    END DO
  END SUBROUTINE Buckling

  SUBROUTINE Longer( Q, m, goal )
    REAL(KIND=dp), ALLOCATABLE :: Q(:,:), R(:,:)
    INTEGER :: m, goal
    ALLOCATE( R(n,goal) )
    R(:,1:m) = Q(:,1:m)
    CALL MOVE_ALLOC( R, Q )
  END SUBROUTINE Longer

  !> All displacements from the unknowns.
  FUNCTION Spread_( x, constants ) RESULT( d )
    REAL(KIND=dp) :: x(:), d(nd)
    LOGICAL :: constants
    INTEGER :: i, k
    DO i = 1, nd
      d(i) = 0.0_dp
      IF ( constants ) d(i) = const(i)
      DO k = ptr(i), ptr(i+1)-1
        d(i) = d(i) + coef(k) * x(col(k))
      END DO
    END DO
  END FUNCTION Spread_

  SUBROUTINE Multiply( v, x, y )
    REAL(KIND=dp) :: v(:), x(:), y(:)
    INTEGER :: i, k
    DO i = 1, n
      y(i) = 0.0_dp
      DO k = A % Rows(i), A % Rows(i+1)-1
        y(i) = y(i) + v(k) * x(A % Cols(k))
      END DO
    END DO
  END SUBROUTINE Multiply

  !> The element matrices in terms of the unknowns, summed into one sparse matrix; prescribed displacements go to the load.
  SUBROUTINE Assemble()
    INTEGER :: ig, e, m, i, j, k, l, nl, top, pass, row, p, q
    INTEGER, ALLOCATABLE :: seen(:), list(:), start(:), ti(:), tj(:), order(:), sorted(:)
    REAL(KIND=dp), ALLOCATABLE :: T(:,:), KT(:,:), Kr(:,:), c(:), tk(:), tm(:), tc(:), th(:)
    LOGICAL :: mass, damp, hyst

    mass = ANY( BTEST( g(:) % mass, 0 ) )
    damp = ANY( BTEST( g(:) % mass, 1 ) )
    hyst = ANY( BTEST( g(:) % mass, 2 ) )
    ALLOCATE( seen(n) )
    seen = 0
    DO pass = 1, 2
      top = n                                         ! first the diagonal, so that every row has one
      IF ( pass == 2 ) THEN
        DO i = 1, n
          ti(i) = i; tj(i) = i
        END DO
        tk(1:n) = 0.0_dp
        IF ( mass ) tm = 0.0_dp
        IF ( damp ) tc = 0.0_dp
        IF ( hyst ) th = 0.0_dp
      END IF
      DO ig = 1, ng
        m = g(ig) % m
        ALLOCATE( list(1), c(m) )
        DO e = 1, g(ig) % ne
          nl = 0
          DO i = 1, m
            DO k = ptr(g(ig) % dofs(i,e)), ptr(g(ig) % dofs(i,e)+1)-1
              IF ( seen(col(k)) == 0 ) THEN
                nl = nl + 1
                seen(col(k)) = nl
                IF ( nl > SIZE(list) ) list = [ list, list ]
                list(nl) = col(k)
              END IF
            END DO
          END DO
          IF ( pass == 2 .AND. nl > 0 ) THEN
            ALLOCATE( T(m,nl), KT(m,nl), Kr(nl,nl) )
            T = 0.0_dp
            DO i = 1, m
              l = g(ig) % dofs(i,e)
              c(i) = const(l)
              DO k = ptr(l), ptr(l+1)-1
                T(i,seen(col(k))) = T(i,seen(col(k))) + coef(k)
              END DO
            END DO
            KT = MATMUL( g(ig) % K(:,:,e), T )
            Kr = MATMUL( TRANSPOSE(T), KT )
            IF ( ANY( c /= 0.0_dp ) ) b(list(1:nl)) = b(list(1:nl)) - MATMUL( c, KT )
            DO j = 1, nl
              DO i = 1, nl
                ti(top+(j-1)*nl+i) = list(i); tj(top+(j-1)*nl+i) = list(j)
                tk(top+(j-1)*nl+i) = 0.5_dp * ( Kr(i,j) + Kr(j,i) )
              END DO
            END DO
            IF ( BTEST( g(ig) % mass, 0 ) ) CALL Reduced( g(ig) % M_(:,:,e), T, top, tm )
            IF ( BTEST( g(ig) % mass, 1 ) ) CALL Reduced( g(ig) % C_(:,:,e), T, top, tc )
            IF ( BTEST( g(ig) % mass, 2 ) ) CALL Reduced( g(ig) % H_(:,:,e), T, top, th )
            top = top + nl*nl
            DEALLOCATE( T, KT, Kr )
          ELSE
            IF ( REAL(top,dp) + REAL(nl,dp)**2 > HUGE(top) ) CALL Fatal( Caller, 'The model is too large' )
            top = top + nl*nl
          END IF
          seen(list(1:nl)) = 0
        END DO
        DEALLOCATE( list, c )
      END DO
      IF ( pass == 1 ) THEN
        ALLOCATE( ti(top), tj(top), tk(top) )
        IF ( mass ) ALLOCATE( tm(top) )
        IF ( damp ) ALLOCATE( tc(top) )
        IF ( hyst ) ALLOCATE( th(top) )
      END IF
    END DO

    ! counting sort by column and then by row; entries of the same place are added up
    ALLOCATE( start(n+1), order(top), sorted(top) )
    CALL Counting( tj, [ (i, i=1,top) ], order )
    CALL Counting( ti, order, sorted )
    A => AllocateMatrix()
    A % FORMAT = MATRIX_CRS
    A % NumberOfRows = n
    ALLOCATE( A % Rows(n+1), A % Diag(n), A % rhs(n) )
    A % rhs = 0.0_dp
    nl = 0; row = 0; q = 0
    DO k = 1, top
      p = sorted(k)
      IF ( ti(p) /= row .OR. tj(p) /= q ) nl = nl + 1
      row = ti(p); q = tj(p)
    END DO
    ALLOCATE( A % Cols(nl), A % Values(nl) )
    A % Values = 0.0_dp
    IF ( mass ) THEN
      ALLOCATE( A % MassValues(nl) )
      A % MassValues = 0.0_dp
    END IF
    IF ( damp ) ALLOCATE( Cval(nl) )
    IF ( damp ) Cval = 0.0_dp
    IF ( hyst ) ALLOCATE( Hval(nl) )
    IF ( hyst ) Hval = 0.0_dp
    nl = 0; row = 0; q = 0
    DO k = 1, top
      p = sorted(k)
      IF ( ti(p) /= row .OR. tj(p) /= q ) THEN
        nl = nl + 1
        IF ( ti(p) /= row ) A % Rows(ti(p)) = nl
        row = ti(p); q = tj(p)
        A % Cols(nl) = q
        IF ( q == row ) A % Diag(row) = nl
      END IF
      A % Values(nl) = A % Values(nl) + tk(p)
      IF ( mass ) A % MassValues(nl) = A % MassValues(nl) + tm(p)
      IF ( damp ) Cval(nl) = Cval(nl) + tc(p)
      IF ( hyst ) Hval(nl) = Hval(nl) + th(p)
    END DO
    A % Rows(n+1) = nl + 1
    A % Symmetric = .TRUE.
    A % Lumped = .FALSE.
    CALL Info( Caller, 'Entries in the matrix: '//I2S(nl), Level=4 )
  END SUBROUTINE Assemble

  !> A matrix of an element in terms of its unknowns, into the list of entries after *top*.
  SUBROUTINE Reduced( Q, T, top, to )
    REAL(KIND=dp) :: Q(:,:), T(:,:), to(:)
    INTEGER :: top
    REAL(KIND=dp) :: R(SIZE(T,2),SIZE(T,2))
    INTEGER :: i, j
    R = MATMUL( TRANSPOSE(T), MATMUL( Q, T ) )
    DO j = 1, SIZE(R,1)
      DO i = 1, SIZE(R,1)
        to(top+(j-1)*SIZE(R,1)+i) = 0.5_dp * ( R(i,j) + R(j,i) )
      END DO
    END DO
  END SUBROUTINE Reduced

  SUBROUTINE Counting( key, from, to )
    INTEGER :: key(:), from(:), to(:)
    INTEGER, ALLOCATABLE :: at(:)
    INTEGER :: k
    ALLOCATE( at(n+1) )
    at = 0
    DO k = 1, SIZE(key)
      at(key(k)+1) = at(key(k)+1) + 1
    END DO
    at(1) = 1
    DO k = 2, n+1
      at(k) = at(k) + at(k-1)
    END DO
    DO k = 1, SIZE(from)
      to(at(key(from(k)))) = from(k)
      at(key(from(k))) = at(key(from(k))) + 1
    END DO
  END SUBROUTINE Counting

  !> The lowest frequencies.  A shift far below the highest frequency lets a body move freely; it is lowered when the wanted
  !> eigenvalues turn out to be smaller than the shift.
  SUBROUTINE Modes()
    REAL(KIND=dp) :: shift, high, far
    INTEGER, ALLOCATABLE :: heavy(:)
    INTEGER :: i, k, try

    IF ( .NOT. ASSOCIATED( A % MassValues ) ) CALL Fatal( Caller, 'No element has mass' )
    ALLOCATE( heavy(0) )
    high = 0.0_dp
    DO i = 1, n
      k = A % Diag(i)
      IF ( A % MassValues(k) > 0.0_dp ) THEN
        heavy = [ heavy, i ]
        high = MAX( high, Kval(k) / A % MassValues(k) )
      END IF
    END DO
    IF ( SIZE(heavy) == 0 ) CALL Fatal( Caller, 'Nothing that can move has mass' )
    shift = 1.0e-12_dp * high
    DO try = 1, 4
      A % Values = Kval
      IF ( SIZE(heavy) <= MAX( Few, 5*ask ) ) THEN
        CALL Dense( heavy, shift )
      ELSE
        CALL Arpack( MIN( ask, SIZE(heavy)/5 ), shift )
      END IF
      far = MAXVAL( ABS( lam(1:MIN(wanted,SIZE(lam))) ) )
      IF ( far >= 0.1_dp*shift .OR. shift <= 1.0e-15_dp*high ) EXIT
      shift = MAX( far, 1.0e-15_dp*high )
    END DO
  END SUBROUTINE Modes

  SUBROUTINE Arpack( neig, shift )
    INTEGER :: neig
    REAL(KIND=dp) :: shift
    COMPLEX(KIND=dp), ALLOCATABLE :: ev(:), ex(:,:)
    ALLOCATE( ev(neig), ex(neig,n) )
    ev = 0.0_dp; ex = 0.0_dp
    CALL ListAddConstReal( Params, 'Eigen System Shift', -shift )
    CALL ListAddConstReal( Params, 'Eigen System Convergence Tolerance', 1.0e-14_dp )
    CALL ListAddInteger( Params, 'Eigen System Lanczos Vectors', MIN( n, 4*neig+1 ) )
    CALL ListAddString( Params, 'Eigen System Select', 'smallest magnitude' )
    CALL ArpackEigenSolve( Solver, A, n, neig, ev, ex )
    lam = REAL( ev, dp )
    vec = TRANSPOSE( REAL( ex, dp ) )
  END SUBROUTINE Arpack

  !> For few unknowns with mass: the eigenvalues of the flexibility between them.
  SUBROUTINE Dense( heavy, shift )
    INTEGER :: heavy(:)
    REAL(KIND=dp) :: shift
    REAL(KIND=dp), ALLOCATABLE :: Mh(:,:), V(:,:), d(:), S(:,:), X_(:,:), F(:,:), Z(:,:), mu(:), rhs(:), y(:)
    INTEGER, ALLOCATABLE :: at(:), keep(:), order(:)
    INTEGER :: h, i, j, k, m
    h = SIZE(heavy)
    ALLOCATE( at(n), Mh(h,h), rhs(n), y(n) )
    at = 0
    at(heavy) = [ (i, i=1,h) ]
    Mh = 0.0_dp
    DO i = 1, h
      DO k = A % Rows(heavy(i)), A % Rows(heavy(i)+1)-1
        IF ( at(A % Cols(k)) > 0 ) Mh(i,at(A % Cols(k))) = A % MassValues(k)
      END DO
    END DO
    CALL SymmetricEigen( Mh, d, V )
    keep = PACK( [ (i, i=1,h) ], d > 1.0e-13_dp * MAXVAL(d) )
    m = SIZE(keep)
    ALLOCATE( S(h,m), X_(n,m), F(m,m) )
    DO j = 1, m
      S(:,j) = V(:,keep(j)) * SQRT( d(keep(j)) )
    END DO
    A % Values = Kval + shift * A % MassValues
    CALL Factorized( .TRUE. )
    DO j = 1, m
      rhs = 0.0_dp; y = 0.0_dp
      rhs(heavy) = S(:,j)
      CALL DirectSolver( A, y, rhs, Solver )
      CALL Factorized( .FALSE. )
      X_(:,j) = y
    END DO
    F = MATMUL( TRANSPOSE(S), X_(heavy,:) )
    F = 0.5_dp * ( F + TRANSPOSE(F) )
    CALL SymmetricEigen( F, mu, Z )
    k = MIN( ask, COUNT( mu > 0.0_dp ) )
    ALLOCATE( order(m) )
    order = [ (i, i=1,m) ]
    DO i = 1, k
      j = i - 1 + MAXLOC( mu(order(i:)), DIM=1 )
      h = order(i); order(i) = order(j); order(j) = h
    END DO
    IF ( ALLOCATED(lam) ) DEALLOCATE( lam, vec )
    ALLOCATE( lam(k), vec(n,k) )
    DO i = 1, k
      lam(i) = 1.0_dp / mu(order(i)) - shift
      vec(:,i) = MATMUL( X_, Z(:,order(i)) ) / mu(order(i))
    END DO
  END SUBROUTINE Dense

  !> Eigenvalues d and vectors V (columns) of a symmetric matrix by cyclic Jacobi rotations; Q is destroyed.
  SUBROUTINE SymmetricEigen( Q, d, V )
    REAL(KIND=dp) :: Q(:,:)
    REAL(KIND=dp), ALLOCATABLE :: d(:), V(:,:)
    REAL(KIND=dp) :: th, t, c, s, w(SIZE(Q,1)), scale
    INTEGER :: n, i, j, sweep
    LOGICAL :: done
    n = SIZE(Q,1)
    ALLOCATE( d(n), V(n,n) )
    V = 0.0_dp
    DO i = 1, n
      V(i,i) = 1.0_dp
    END DO
    scale = MAXVAL( ABS(Q) )
    DO sweep = 1, 60
      done = .TRUE.
      DO j = 2, n
        DO i = 1, j-1
          IF ( ABS(Q(i,j)) <= 1.0e-17_dp * scale .OR. ABS(Q(i,j)) <= 1.0e-17_dp * SQRT( ABS(Q(i,i)*Q(j,j)) ) ) CYCLE
          done = .FALSE.
          th = ( Q(j,j) - Q(i,i) ) / ( 2 * Q(i,j) )
          t = SIGN( 1.0_dp, th ) / ( ABS(th) + SQRT( 1 + th*th ) )
          c = 1 / SQRT( 1 + t*t ); s = t * c
          w = Q(:,i)
          Q(:,i) = c*w - s*Q(:,j)
          Q(:,j) = s*w + c*Q(:,j)
          w = Q(i,:)
          Q(i,:) = c*w - s*Q(j,:)
          Q(j,:) = s*w + c*Q(j,:)
          Q(i,j) = 0.0_dp; Q(j,i) = 0.0_dp
          w = V(:,i)
          V(:,i) = c*w - s*V(:,j)
          V(:,j) = s*w + c*V(:,j)
        END DO
      END DO
      IF ( done ) EXIT
    END DO
    DO i = 1, n
      d(i) = Q(i,i)
    END DO
  END SUBROUTINE SymmetricEigen

END SUBROUTINE ElementAssemblySolver
