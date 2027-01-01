      PROGRAM NASTRN
      CHARACTER*80 VALUE
      CHARACTER*80 CARD
      INTEGER IDBLEN, IOCMEM, N
      VALUE = ' '
      CALL GETENV ( 'DBMEM', VALUE )
      WRITE(0,*) 'DBMEM=[', TRIM(VALUE), ']'
      READ ( VALUE, * ) IDBLEN
      CALL GETENV ( 'OCMEM', VALUE )
      READ ( VALUE, * ) IOCMEM
      CALL GETENV ( 'RFDIR', VALUE )
      WRITE(0,*) 'RFDIR=[', TRIM(VALUE), ']'
      N = 0
   10 READ(5,'(A)',END=20) CARD
      N = N + 1
      GOTO 10
   20 WRITE(6,*) 'OK', IDBLEN, IOCMEM, N
      END
