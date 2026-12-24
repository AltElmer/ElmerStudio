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
!>                largest number of modes to ask for, 0
!>   ptr(nd+1), col(nm), coef(nm), const(nd)      displacement i = sum coef(k)*x(col(k)) + const(i), k = ptr(i)..ptr(i+1)-1
!>   load(nd)
!>   per group:   ne, m, mass (0 or 1), 0; dofs(m,ne); K(m,m,ne); and with mass M(m,m,ne)
!>
!> Result File:
!>   static:      1, 1; displacements(nd)
!>   modal:       2, number of modes; for each: eigenvalue, displacements(nd)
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
    REAL(KIND=dp), ALLOCATABLE :: K(:,:,:), M_(:,:,:)
  END TYPE Group_t

  CHARACTER(*), PARAMETER :: Caller = 'ElementAssembly'
  INTEGER, PARAMETER :: Magic = 20261224, Few = 200, Many = 20000
  TYPE(Group_t), ALLOCATABLE :: g(:)
  TYPE(Matrix_t), POINTER :: A
  TYPE(ValueList_t), POINTER :: Params
  INTEGER :: head(8), nd, n, nm, ng, wanted, ask, i, j, u, ios
  INTEGER, ALLOCATABLE :: ptr(:), col(:)
  REAL(KIND=dp), ALLOCATABLE :: coef(:), const(:), load(:), b(:), x(:), Kval(:), lam(:), vec(:,:)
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
  nd = head(2); n = head(3); nm = head(4); ng = head(5); wanted = head(6); ask = head(7)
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
    IF ( ios == 0 .AND. g(i) % mass == 1 ) THEN
      ALLOCATE( g(i) % M_(g(i) % m, g(i) % m, g(i) % ne) )
      READ( u, IOSTAT=ios ) g(i) % M_
    END IF
    IF ( ios /= 0 ) CALL Fatal( Caller, 'The assembly file ends early' )
    IF ( MINVAL(g(i) % dofs) < 1 .OR. MAXVAL(g(i) % dofs) > nd ) &
        CALL Fatal( Caller, 'An element refers to a displacement that does not exist' )
  END DO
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

  IF ( wanted == 0 ) THEN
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
    REAL(KIND=dp), ALLOCATABLE :: T(:,:), KT(:,:), Kr(:,:), Mr(:,:), c(:), tk(:), tm(:)
    LOGICAL :: mass

    mass = ANY( g(:) % mass == 1 )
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
            IF ( g(ig) % mass == 1 ) Mr = MATMUL( TRANSPOSE(T), MATMUL( g(ig) % M_(:,:,e), T ) )
            DO j = 1, nl
              DO i = 1, nl
                top = top + 1
                ti(top) = list(i); tj(top) = list(j)
                tk(top) = 0.5_dp * ( Kr(i,j) + Kr(j,i) )
                IF ( g(ig) % mass == 1 ) tm(top) = 0.5_dp * ( Mr(i,j) + Mr(j,i) )
              END DO
            END DO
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
    END DO
    A % Rows(n+1) = nl + 1
    A % Symmetric = .TRUE.
    A % Lumped = .FALSE.
    CALL Info( Caller, 'Entries in the matrix: '//I2S(nl), Level=4 )
  END SUBROUTINE Assemble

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
